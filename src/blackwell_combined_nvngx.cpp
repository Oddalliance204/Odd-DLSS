// =============================================================================
// Blackwell SM 12.0 Combined NGX Core Proxy DLL (Odd DLSS ??? nvngx.dll)
//   - Preset A ( 1): Blackwell SM 12.0 Turbo DLSS 4      Preset K (FP8 Mode 16)
//   - Preset N (14): Blackwell SM 12.0 Optimized DLSS 4.5 Preset M v1.6.1 Exact (Pure-FP8)
//   - Preset O (15): Blackwell SM 12.0 Optimized DLSS 4.5 Preset M v1.6.1 Fast  (Pure-FP8)
//   - Presets Default / B-M (0, 2..13): 100% unmodified passthrough to Stock NVIDIA DLSS
//   - Native D3D12 & D3D11 NVAPI CUBIN execution (zero CUDA runtime dependency)
//   - Single-file weight-free proxy: auto-extracts & caches weights once in %LOCALAPPDATA%\OddDLSS\
// =============================================================================

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <d3d12.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssg.h>
#include <nvsdk_ngx_params.h>

#include "nvngx_assets.h"
#include "optiscaler_plugin.h"
#include "nvapi_k_pipeline.h"
#include "nvapi_d3d11_k_pipeline.h"
#include "vk_k_pipeline.h"
#include "preset_m/nvapi_cubin_pipeline.h"
#include "preset_m/nvapi_d3d11_cubin_pipeline.h"
#include "preset_m/vk_cubin_pipeline.h"
#include "preset_l/nvapi_cubin_pipeline_l.h"
#include "preset_l/nvapi_d3d11_cubin_pipeline_l.h"

namespace bpk { bool extract_preset_k_from_dll(const std::string& dll_path, const std::string& out_path, std::string* err = nullptr); }
namespace bpm { bool extract_preset_m_from_dll(const std::string& dll_path, const std::string& out_path, std::string* err = nullptr); }
namespace bpl { bool extract_preset_l_from_dll(const std::string& dll_path, const std::string& out_path, std::string* err = nullptr); }

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Microsoft::WRL::ComPtr;

// =============================================================================
// 1. Export table shared with nvngx_forward.asm (MUST match indices 0..74!)
// =============================================================================
static constexpr int kNumExports = 75;
static const char* const kExportNames[kNumExports] = {
    "NVSDK_NGX_CUDA_AllocateParameters",                        // 0
    "NVSDK_NGX_CUDA_CreateFeature",                             // 1
    "NVSDK_NGX_CUDA_CreateFeature1",                            // 2
    "NVSDK_NGX_CUDA_DestroyParameters",                         // 3
    "NVSDK_NGX_CUDA_EvaluateFeature",                           // 4
    "NVSDK_NGX_CUDA_GetCapabilityParameters",                   // 5
    "NVSDK_NGX_CUDA_GetDeviceCapabilityParameters",             // 6
    "NVSDK_NGX_CUDA_GetFeatureRequirements",                    // 7
    "NVSDK_NGX_CUDA_GetParameters",                             // 8
    "NVSDK_NGX_CUDA_GetScratchBufferSize",                      // 9
    "NVSDK_NGX_CUDA_Init",                                      // 10
    "NVSDK_NGX_CUDA_Init_Ext",                                  // 11
    "NVSDK_NGX_CUDA_Init_Ext1",                                 // 12
    "NVSDK_NGX_CUDA_Init_ProjectID",                            // 13
    "NVSDK_NGX_CUDA_ReleaseFeature",                            // 14
    "NVSDK_NGX_CUDA_Shutdown",                                  // 15
    "NVSDK_NGX_CUDA_Shutdown1",                                 // 16
    "NVSDK_NGX_D3D11_AllocateParameters",                       // 17
    "NVSDK_NGX_D3D11_CreateFeature",                            // 18
    "NVSDK_NGX_D3D11_DestroyParameters",                        // 19
    "NVSDK_NGX_D3D11_EvaluateFeature",                          // 20
    "NVSDK_NGX_D3D11_GetCapabilityParameters",                  // 21
    "NVSDK_NGX_D3D11_GetDeviceCapabilityParameters",            // 22
    "NVSDK_NGX_D3D11_GetFeatureRequirements",                   // 23
    "NVSDK_NGX_D3D11_GetParameters",                            // 24
    "NVSDK_NGX_D3D11_GetScratchBufferSize",                     // 25
    "NVSDK_NGX_D3D11_Init",                                     // 26
    "NVSDK_NGX_D3D11_Init_Ext",                                 // 27
    "NVSDK_NGX_D3D11_Init_ProjectID",                           // 28
    "NVSDK_NGX_D3D11_ReleaseFeature",                           // 29
    "NVSDK_NGX_D3D11_Shutdown",                                 // 30
    "NVSDK_NGX_D3D11_Shutdown1",                                // 31
    "NVSDK_NGX_D3D12_AllocateParameters",                       // 32
    "NVSDK_NGX_D3D12_CreateFeature",                            // 33
    "NVSDK_NGX_D3D12_DestroyParameters",                        // 34
    "NVSDK_NGX_D3D12_EvaluateFeature",                          // 35
    "NVSDK_NGX_D3D12_GetCapabilityParameters",                  // 36
    "NVSDK_NGX_D3D12_GetDeviceCapabilityParameters",            // 37
    "NVSDK_NGX_D3D12_GetFeatureRequirements",                   // 38
    "NVSDK_NGX_D3D12_GetParameters",                            // 39
    "NVSDK_NGX_D3D12_GetScratchBufferSize",                     // 40
    "NVSDK_NGX_D3D12_Init",                                     // 41
    "NVSDK_NGX_D3D12_Init_Ext",                                 // 42
    "NVSDK_NGX_D3D12_Init_ProjectID",                           // 43
    "NVSDK_NGX_D3D12_ReleaseFeature",                           // 44
    "NVSDK_NGX_D3D12_Shutdown",                                 // 45
    "NVSDK_NGX_D3D12_Shutdown1",                                // 46
    "NVSDK_NGX_OTA_UPDATES_CheckForUpdate",                     // 47
    "NVSDK_NGX_OTA_UPDATES_GetPath",                            // 48
    "NVSDK_NGX_OTA_UPDATES_Install",                            // 49
    "NVSDK_NGX_OTA_UPDATES_Register",                           // 50
    "NVSDK_NGX_OTA_UPDATES_Unregister",                         // 51
    "NVSDK_NGX_OTA_UPDATES_Update",                             // 52
    "NVSDK_NGX_UpdateFeature",                                  // 53
    "NVSDK_NGX_VULKAN_AllocateParameters",                      // 54
    "NVSDK_NGX_VULKAN_CreateFeature",                           // 55
    "NVSDK_NGX_VULKAN_CreateFeature1",                          // 56
    "NVSDK_NGX_VULKAN_DestroyParameters",                       // 57
    "NVSDK_NGX_VULKAN_EvaluateFeature",                         // 58
    "NVSDK_NGX_VULKAN_GetCapabilityParameters",                 // 59
    "NVSDK_NGX_VULKAN_GetDeviceCapabilityParameters",           // 60
    "NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements",   // 61
    "NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements", // 62
    "NVSDK_NGX_VULKAN_GetFeatureRequirements",                  // 63
    "NVSDK_NGX_VULKAN_GetParameters",                           // 64
    "NVSDK_NGX_VULKAN_GetScratchBufferSize",                    // 65
    "NVSDK_NGX_VULKAN_Init",                                    // 66
    "NVSDK_NGX_VULKAN_Init_Ext",                                // 67
    "NVSDK_NGX_VULKAN_Init_Ext2",                               // 68
    "NVSDK_NGX_VULKAN_Init_ProjectID",                          // 69
    "NVSDK_NGX_VULKAN_Init_ProjectID_Ext",                      // 70
    "NVSDK_NGX_VULKAN_ReleaseFeature",                          // 71
    "NVSDK_NGX_VULKAN_RequiredExtensions",                      // 72
    "NVSDK_NGX_VULKAN_Shutdown",                                // 73
    "NVSDK_NGX_VULKAN_Shutdown1"                                // 74
};

extern "C" {
void* g_real_export_ptrs[kNumExports] = {};
void* bpk_resolve_real_export(int idx);
}

// =============================================================================
// 2. Globals, Logging, INI Config, Embedded RCDATA, and Real _nvngx.dll Loader
// =============================================================================
namespace {

static constexpr unsigned int kPresetAEnum = 1u;  // Preset A -> K (FP8)
static constexpr unsigned int kPresetBEnum = 2u;  // Preset B -> Exact L
static constexpr unsigned int kPresetCEnum = 3u;  // Preset C -> Fast L (Turbo)
static constexpr unsigned int kPresetKEnum = 11u; // NVSDK_NGX_DLSS_Hint_Render_Preset_K
static constexpr unsigned int kPresetLEnum = 12u; // NVSDK_NGX_DLSS_Hint_Render_Preset_L
static constexpr unsigned int kPresetMEnum = 13u; // NVSDK_NGX_DLSS_Hint_Render_Preset_M
static constexpr unsigned int kPresetNEnum = 14u; // Preset N -> Exact M
static constexpr unsigned int kPresetOEnum = 15u; // Preset O -> Fast M

HMODULE g_self_module = nullptr;
std::wstring g_self_path;
std::wstring g_self_dir;

std::mutex g_log_mtx;
FILE* g_log_fp = nullptr;
bool g_log_inited = false;

std::mutex g_real_mtx;
HMODULE g_real_nvngx = nullptr;
std::wstring g_driverstore_dir;

std::mutex g_init_ctx_mtx;
unsigned long long g_last_app_id = 231313132ull;
std::wstring g_last_app_data_path;
std::vector<std::wstring> g_ngx_search_dirs;

ID3D12Device* g_d3d12_device = nullptr;
ID3D11Device* g_d3d11_device = nullptr;

struct VkDeviceContext {
    VkInstance                inst = VK_NULL_HANDLE;
    VkPhysicalDevice          pd   = VK_NULL_HANDLE;
    VkDevice                  dev  = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr   gdpa = nullptr;
};
std::mutex g_vk_ctx_mtx;
std::unordered_map<VkDevice, VkDeviceContext> g_vk_devices;
VkDevice g_last_vk_device = VK_NULL_HANDLE;

static void record_vk_device_context(VkInstance inst, VkPhysicalDevice pd, VkDevice dev,
                                     PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa) {
    if (!dev) return;
    std::lock_guard<std::mutex> lk(g_vk_ctx_mtx);
    auto& ctx = g_vk_devices[dev];
    if (inst) ctx.inst = inst;
    if (pd)   ctx.pd   = pd;
    ctx.dev = dev;
    if (gipa) ctx.gipa = gipa;
    if (gdpa) ctx.gdpa = gdpa;
    g_last_vk_device = dev;
}

static bool lookup_vk_device_context(VkDevice dev, VkDeviceContext& out) {
    std::lock_guard<std::mutex> lk(g_vk_ctx_mtx);
    VkDevice key = dev ? dev : g_last_vk_device;
    if (key) {
        auto it = g_vk_devices.find(key);
        if (it != g_vk_devices.end()) { out = it->second; return true; }
    }
    if (!g_vk_devices.empty()) {
        out = g_vk_devices.begin()->second;
        return true;
    }
    return false;
}

enum class EngineMode : int {
    Off           = 0,
    PresetM_Exact = 1, // DLSS 4.5 Preset M v1.6.1 Exact (Pure-FP8)
    PresetM_Fast  = 2, // DLSS 4.5 Preset M v1.6.1 Fast  (Pure-FP8)
    PresetK_FP8   = 3, // DLSS 4   Preset K FP8 + QAT
    PresetK_Fast  = 4, // DLSS 4   Preset K FP8 Turbo (Mode 16)
    PresetL_Exact = 5, // DLSS 4.5 Preset L Exact (4x4+Cat5+5x5 Pure-FP8)
    PresetL_Fast  = 6, // DLSS 4.5 Preset L Fast  (Turbo 2x2+1tap-H2+TEX Pure-FP8)
};

enum class TriggerMode : int {
    Preset = 0, // Intercept Preset A (1), N (14), and O (15); pass Default/B-M to stock DLSS
    Always = 1, // Intercept all DLSS SuperSampling presets
};

enum class GpuArch : int {
    Unknown = 0,
    SM89    = 89,  // NVIDIA Ada Lovelace (RTX 40-series)
    SM120   = 120, // NVIDIA Blackwell (RTX 50-series)
};

static const char* gpu_arch_tag(GpuArch arch) {
    switch (arch) {
        case GpuArch::SM89:  return "SM89";
        case GpuArch::SM120: return "SM120";
        default:             return "SM?";
    }
}

static const char* gpu_arch_name(GpuArch arch) {
    switch (arch) {
        case GpuArch::SM89:  return "Ada SM 8.9";
        case GpuArch::SM120: return "Blackwell SM 12.0";
        default:             return "Unknown";
    }
}

static const char* engine_mode_name(EngineMode m, GpuArch arch = GpuArch::Unknown) {
    if (arch == GpuArch::SM89) {
        switch (m) {
            case EngineMode::PresetM_Exact: return "Exact M (SM89 Pure-FP8)";
            case EngineMode::PresetM_Fast:  return "Fast M (SM89 Pure-FP8)";
            case EngineMode::PresetK_FP8:   return "K (FP8 QAT SM89)";
            case EngineMode::PresetK_Fast:  return "K (FP8 Turbo SM89)";
            case EngineMode::PresetL_Exact: return "Exact L (SM89 Pure-FP8)";
            case EngineMode::PresetL_Fast:  return "Fast L (SM89 Turbo Pure-FP8)";
            default:                        return "off";
        }
    }
    switch (m) {
        case EngineMode::PresetM_Exact: return "Exact M (SM120 Pure-FP8)";
        case EngineMode::PresetM_Fast:  return "Fast M (SM120 Pure-FP8)";
        case EngineMode::PresetK_FP8:   return "K (FP8 QAT SM120)";
        case EngineMode::PresetK_Fast:  return "K (FP8 Turbo SM120)";
        case EngineMode::PresetL_Exact: return "Exact L (SM120 Pure-FP8)";
        case EngineMode::PresetL_Fast:  return "Fast L (SM120 Turbo Pure-FP8)";
        default:                        return "off";
    }
}

static bool engine_is_preset_m(EngineMode m) {
    return m == EngineMode::PresetM_Exact || m == EngineMode::PresetM_Fast;
}

static bool engine_is_preset_l(EngineMode m) {
    return m == EngineMode::PresetL_Exact || m == EngineMode::PresetL_Fast;
}

static EngineMode parse_engine_mode(const wchar_t* s, EngineMode def_val) {
    if (!s || !s[0]) return def_val;
    if (_wcsicmp(s, L"m_exact") == 0 || _wcsicmp(s, L"m") == 0 || _wcsicmp(s, L"exact") == 0 || _wcsicmp(s, L"exact_m") == 0) return EngineMode::PresetM_Exact;
    if (_wcsicmp(s, L"m_fast") == 0  || _wcsicmp(s, L"fast") == 0 || _wcsicmp(s, L"fast_m") == 0) return EngineMode::PresetM_Fast;
    if (_wcsicmp(s, L"l_exact") == 0 || _wcsicmp(s, L"l") == 0 || _wcsicmp(s, L"exact_l") == 0) return EngineMode::PresetL_Exact;
    if (_wcsicmp(s, L"l_fast") == 0  || _wcsicmp(s, L"l_turbo") == 0 || _wcsicmp(s, L"fast_l") == 0) return EngineMode::PresetL_Fast;
    if (_wcsicmp(s, L"k_fp8") == 0   || _wcsicmp(s, L"k") == 0 || _wcsicmp(s, L"fp8") == 0) return EngineMode::PresetK_FP8;
    if (_wcsicmp(s, L"k_fast") == 0  || _wcsicmp(s, L"k_turbo") == 0 || _wcsicmp(s, L"turbo") == 0) return EngineMode::PresetK_Fast;
    if (_wcsicmp(s, L"off") == 0     || _wcsicmp(s, L"disabled") == 0 || _wcsicmp(s, L"0") == 0) return EngineMode::Off;
    return def_val;
}

struct RuntimeConfig {
    bool loaded = false;
    bool enabled = true;
    TriggerMode trigger_mode = TriggerMode::Preset;
    EngineMode preset_a_mode = EngineMode::PresetK_Fast;  // Preset A (1)  = K (FP8)
    EngineMode preset_b_mode = EngineMode::PresetL_Exact; // Preset B (2)  = Exact L
    EngineMode preset_c_mode = EngineMode::PresetL_Fast;  // Preset C (3)  = Fast L (Turbo)
    EngineMode preset_n_mode = EngineMode::PresetM_Exact; // Preset N (14) = Exact M
    EngineMode preset_o_mode = EngineMode::PresetM_Fast;  // Preset O (15) = Fast M
    std::string weights_path_m;
    std::string weights_path_k;
    std::string weights_path_l;
};
RuntimeConfig g_cfg;
std::atomic<bool> g_use_blackwell{true};

// OptiScaler Plugin SDK state (active when loaded via custom\ODD DLSS\dlss\nvngx.dll)
static constexpr int32_t kOptiPresetCount = 6;
static const char* const kOptiPresetNames[kOptiPresetCount] = {
    "K (FP8)",
    "Exact M",
    "Fast M",
    "Exact L",
    "Fast L",
    "Follow OptiScaler Preset",
};
static const char* const kOptiPresetDescs[kOptiPresetCount] = {
    "DLSS 4 Preset K — FP8 Turbo Mode 16 (50.03 dB, 1.42x-1.55x vs Stock K)",
    "DLSS 4.5 Preset M — v1.6.1 Exact Pure-FP8 (52.94 dB, 0 out, 1.22x vs Stock M)",
    "DLSS 4.5 Preset M — v1.6.1 Fast Pure-FP8 (48.46 dB, 1.34x-1.38x vs Stock M)",
    "DLSS 4.5 Preset L — Exact 4x4+Cat5+5x5 Pure-FP8 (53.19 / 59.79 dB, 0 out)",
    "DLSS 4.5 Preset L — Turbo 2x2+1tap-H2+TEX Pure-FP8 (57.90 dB @ 4K, 1.62x vs Stock L)",
    "Maps OptiScaler Render Presets: A=K(FP8), N=Exact M, O=Fast M, L/B=Exact L, C=Fast L",
};
const OptiPluginApi* g_opti_api = nullptr;
OptiPlugin*          g_opti_plugin = nullptr;
std::atomic<bool>    g_opti_plugin_active{false};
std::atomic<int32_t> g_opti_preset_idx{0}; // Default: 0 = K (FP8) in custom upscaler mode
bool                 g_opti_unsaved = false;

std::mutex  g_status_mtx;
std::string g_status_api = "None";
std::string g_status_engine = "Idle";
std::string g_status_gpu = "Detecting...";
std::string g_status_res = "-";

static void update_runtime_status(const char* api_tag, const char* eng, const std::string& gpu, int rw, int rh, int ow, int oh) {
    std::lock_guard<std::mutex> lk(g_status_mtx);
    g_status_api = api_tag ? api_tag : "-";
    g_status_engine = eng ? eng : "-";
    if (!gpu.empty()) g_status_gpu = gpu;
    char rb[64];
    snprintf(rb, sizeof(rb), "%dx%d -> %dx%d", rw, rh, ow, oh);
    g_status_res = rb;
}

static bool is_optiscaler_custom_provider() {
    if (g_opti_plugin_active.load(std::memory_order_relaxed)) return true;
    // Also detect custom\<name>\dlss\ path even before OptiPluginInit finishes
    if (!g_self_path.empty()) {
        std::wstring low = g_self_path;
        for (auto& ch : low) ch = towlower(ch);
        if (low.find(L"\\custom\\") != std::wstring::npos) return true;
    }
    return false;
}

static EngineMode opti_preset_idx_to_mode(int32_t idx) {
    switch (idx) {
        case 0: return EngineMode::PresetK_Fast;
        case 1: return EngineMode::PresetM_Exact;
        case 2: return EngineMode::PresetM_Fast;
        case 3: return EngineMode::PresetL_Exact;
        case 4: return EngineMode::PresetL_Fast;
        default: return EngineMode::Off;
    }
}

static std::wstring get_parent_dir(const std::wstring& path) {
    size_t slash = path.find_last_of(L"\\/");
    return (slash != std::wstring::npos) ? path.substr(0, slash) : L"";
}

static void record_init_context(unsigned long long app_id, const wchar_t* app_data_path, const NVSDK_NGX_FeatureCommonInfo* info) {
    std::lock_guard<std::mutex> lk(g_init_ctx_mtx);
    if (app_id != 0ull) g_last_app_id = app_id;
    if (app_data_path && app_data_path[0]) g_last_app_data_path = app_data_path;
    if (info && info->PathListInfo.Length > 0 && info->PathListInfo.Path) {
        for (unsigned int i = 0; i < info->PathListInfo.Length; ++i) {
            const wchar_t* p = info->PathListInfo.Path[i];
            if (!p || !p[0]) continue;
            std::wstring wp(p);
            bool exists = false;
            for (const auto& ex : g_ngx_search_dirs) {
                if (_wcsicmp(ex.c_str(), wp.c_str()) == 0) { exists = true; break; }
            }
            if (!exists) g_ngx_search_dirs.push_back(std::move(wp));
        }
    }
}

std::atomic<const char*> g_last_breadcrumb{"init"};

static void format_addr_module(void* addr, char* out, size_t out_sz) {
    HMODULE hmod = nullptr;
    wchar_t mod_path[MAX_PATH]{};
    uintptr_t rva = 0;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(addr), &hmod) && hmod) {
        GetModuleFileNameW(hmod, mod_path, MAX_PATH);
        rva = reinterpret_cast<uintptr_t>(addr) - reinterpret_cast<uintptr_t>(hmod);
        const wchar_t* base = wcsrchr(mod_path, L'\\');
        base = base ? (base + 1) : mod_path;
        char mod_u8[MAX_PATH]{};
        WideCharToMultiByte(CP_UTF8, 0, base, -1, mod_u8, MAX_PATH, nullptr, nullptr);
        snprintf(out, out_sz, "%s+0x%llX (%p)", mod_u8, (unsigned long long)rva, addr);
    } else {
        snprintf(out, out_sz, "%p", addr);
    }
}

static LONG WINAPI crash_diag_veh(EXCEPTION_POINTERS* ep) {
    if (!ep || !ep->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION && code != EXCEPTION_STACK_OVERFLOW) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    uintptr_t bad_va = (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        ? ep->ExceptionRecord->ExceptionInformation[1] : 0;
    if (g_log_fp) {
        char top_sym[320]{};
        format_addr_module(ep->ExceptionRecord->ExceptionAddress, top_sym, sizeof(top_sym));
        fprintf(g_log_fp, "[CRASH_VEH] tid=%lu code=0x%08lX rip=%s target=0x%llX step=%s\n",
                (unsigned long)GetCurrentThreadId(), (unsigned long)code, top_sym,
                (unsigned long long)bad_va, g_last_breadcrumb.load());
        void* frames[20]{};
        USHORT n = CaptureStackBackTrace(0, 20, frames, nullptr);
        for (USHORT i = 0; i < n; ++i) {
            char fsym[320]{};
            format_addr_module(frames[i], fsym, sizeof(fsym));
            fprintf(g_log_fp, "  [bt %02u] %s\n", unsigned(i), fsym);
        }
        fflush(g_log_fp);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

void log_msg(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_log_mtx);
    if (!g_log_inited && !g_self_dir.empty()) {
        g_log_inited = true;
        std::wstring lp = g_self_dir + L"\\blackwell_nvngx.log";
        g_log_fp = _wfopen(lp.c_str(), L"w");
        AddVectoredExceptionHandler(0, crash_diag_veh);
    }
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    SYSTEMTIME st{};
    GetLocalTime(&st);
    char line[1152];
    snprintf(line, sizeof(line), "[%02u:%02u:%02u.%03u] [BlackwellNGX] %s\n",
             st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, buf);
    OutputDebugStringA(line);
    if (g_log_fp) {
        fputs(line, g_log_fp);
        fflush(g_log_fp);
    }
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

bool paths_equal_ci(const std::wstring& a, const std::wstring& b) {
    if (a.empty() || b.empty()) return false;
    wchar_t fa[MAX_PATH] = {}, fb[MAX_PATH] = {};
    GetFullPathNameW(a.c_str(), MAX_PATH, fa, nullptr);
    GetFullPathNameW(b.c_str(), MAX_PATH, fb, nullptr);
    return _wcsicmp(fa, fb) == 0;
}

bool load_rcdata(int res_id, const uint8_t*& out_ptr, uint32_t& out_size) {
    if (!g_self_module) return false;
    HRSRC hres = FindResourceW(g_self_module, MAKEINTRESOURCEW(res_id), MAKEINTRESOURCEW(10)); // RT_RCDATA
    if (!hres) return false;
    DWORD sz = SizeofResource(g_self_module, hres);
    HGLOBAL hmem = LoadResource(g_self_module, hres);
    if (!hmem || sz == 0) return false;
    const void* p = LockResource(hmem);
    if (!p) return false;
    out_ptr = static_cast<const uint8_t*>(p);
    out_size = uint32_t(sz);
    return true;
}

void load_config_once() {
    if (g_cfg.loaded) return;
    g_cfg.loaded = true;
    std::wstring ini_path = g_self_dir + L"\\blackwell_nvngx.ini";
    DWORD attr = GetFileAttributesW(ini_path.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        int en = GetPrivateProfileIntW(L"BlackwellNGX", L"Enabled", 1, ini_path.c_str());
        wchar_t tbuf[64] = {}, abuf[64] = {}, bbuf[64] = {}, cbuf[64] = {}, nbuf[64] = {}, obuf[64] = {};
        wchar_t wmbuf[MAX_PATH] = {}, wkbuf[MAX_PATH] = {}, wlbuf[MAX_PATH] = {};
        GetPrivateProfileStringW(L"BlackwellNGX", L"TriggerMode", L"preset", tbuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"PresetA", L"k_fast", abuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"PresetB", L"l_exact", bbuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"PresetC", L"l_fast", cbuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"PresetN", L"m_exact", nbuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"PresetO", L"m_fast", obuf, 64, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"WeightsPathM", L"", wmbuf, MAX_PATH, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"WeightsPathK", L"", wkbuf, MAX_PATH, ini_path.c_str());
        GetPrivateProfileStringW(L"BlackwellNGX", L"WeightsPathL", L"", wlbuf, MAX_PATH, ini_path.c_str());
        g_cfg.enabled = (en != 0);
        g_cfg.trigger_mode = (_wcsicmp(tbuf, L"always") == 0) ? TriggerMode::Always : TriggerMode::Preset;
        g_cfg.preset_a_mode = parse_engine_mode(abuf, EngineMode::PresetK_Fast);
        g_cfg.preset_b_mode = parse_engine_mode(bbuf, EngineMode::PresetL_Exact);
        g_cfg.preset_c_mode = parse_engine_mode(cbuf, EngineMode::PresetL_Fast);
        g_cfg.preset_n_mode = parse_engine_mode(nbuf, EngineMode::PresetM_Exact);
        g_cfg.preset_o_mode = parse_engine_mode(obuf, EngineMode::PresetM_Fast);
        if (wmbuf[0]) g_cfg.weights_path_m = wide_to_utf8(wmbuf);
        if (wkbuf[0]) g_cfg.weights_path_k = wide_to_utf8(wkbuf);
        if (wlbuf[0]) g_cfg.weights_path_l = wide_to_utf8(wlbuf);
        g_use_blackwell.store(g_cfg.enabled);
        log_msg("Loaded INI: Enabled=%d TriggerMode=%s PresetA='%s' PresetB='%s' PresetC='%s' PresetN='%s' PresetO='%s'",
                en, g_cfg.trigger_mode == TriggerMode::Always ? "always" : "preset",
                engine_mode_name(g_cfg.preset_a_mode), engine_mode_name(g_cfg.preset_b_mode), engine_mode_name(g_cfg.preset_c_mode),
                engine_mode_name(g_cfg.preset_n_mode), engine_mode_name(g_cfg.preset_o_mode));
    } else {
        log_msg("Defaults active: customProvider=%d | A='%s' B='%s' C='%s' N='%s' O='%s'",
                int(is_optiscaler_custom_provider()),
                engine_mode_name(g_cfg.preset_a_mode), engine_mode_name(g_cfg.preset_b_mode), engine_mode_name(g_cfg.preset_c_mode),
                engine_mode_name(g_cfg.preset_n_mode), engine_mode_name(g_cfg.preset_o_mode));
    }
}

bool read_reg_wstring(HKEY root, const wchar_t* subkey, const wchar_t* valname, std::wstring& out) {
    HKEY k = nullptr;
    if (RegOpenKeyExW(root, subkey, 0, KEY_READ, &k) != ERROR_SUCCESS) return false;
    wchar_t buf[MAX_PATH] = {};
    DWORD sz = sizeof(buf);
    DWORD type = 0;
    LONG r = RegQueryValueExW(k, valname, nullptr, &type, reinterpret_cast<LPBYTE>(buf), &sz);
    RegCloseKey(k);
    if (r == ERROR_SUCCESS && (type == REG_SZ || type == REG_EXPAND_SZ) && buf[0]) {
        out = buf;
        return true;
    }
    return false;
}

bool is_export_hooked(void* fn_ptr) {
    if (!fn_ptr) return false;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(fn_ptr);
    if (p[0] == 0xE9 || p[0] == 0xEB) return true;
    if (p[0] == 0xFF && p[1] == 0x25) return true;
    if (p[0] == 0x48 && p[1] == 0xB8 && p[10] == 0xFF && p[11] == 0xE0) return true;
    return false;
}

bool module_has_hooked_ngx_exports(HMODULE m) {
    const char* probes[] = {
        "NVSDK_NGX_D3D12_Init",
        "NVSDK_NGX_D3D12_Init_Ext",
        "NVSDK_NGX_D3D12_Init_ProjectID",
        "NVSDK_NGX_D3D12_CreateFeature",
        "NVSDK_NGX_D3D12_EvaluateFeature",
        "NVSDK_NGX_D3D12_GetFeatureRequirements",
        "NVSDK_NGX_D3D12_GetCapabilityParameters"
    };
    for (const char* name : probes) {
        void* p = reinterpret_cast<void*>(GetProcAddress(m, name));
        if (is_export_hooked(p)) {
            log_msg("Detected inline hook on %s (%p) -> loading clean copy", name, p);
            return true;
        }
    }
    return false;
}

HMODULE load_clean_temp_copy(const std::wstring& src_path) {
    WIN32_FILE_ATTRIBUTE_DATA src_fad{};
    if (!GetFileAttributesExW(src_path.c_str(), GetFileExInfoStandard, &src_fad) ||
        (src_fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        return nullptr;
    }
    wchar_t tmp_dir[MAX_PATH] = {};
    DWORD tlen = GetTempPathW(MAX_PATH, tmp_dir);
    if (tlen == 0 || tlen >= MAX_PATH - 48) return nullptr;

    std::wstring sub_dir = std::wstring(tmp_dir) + L"bw_nvngx.dll";
    CreateDirectoryW(sub_dir.c_str(), nullptr);

    const std::wstring candidates[3] = {
        sub_dir + L"\\real_core.dll",
        std::wstring(tmp_dir) + L"bw_real_nvngx.dll",
        std::wstring(tmp_dir) + L"bw_real_ngxcore.dll"
    };

    for (const auto& dst_path : candidates) {
        bool need_copy = true;
        WIN32_FILE_ATTRIBUTE_DATA dst_fad{};
        if (GetFileAttributesExW(dst_path.c_str(), GetFileExInfoStandard, &dst_fad)) {
            if (dst_fad.nFileSizeLow == src_fad.nFileSizeLow &&
                dst_fad.nFileSizeHigh == src_fad.nFileSizeHigh &&
                CompareFileTime(&dst_fad.ftLastWriteTime, &src_fad.ftLastWriteTime) == 0) {
                need_copy = false;
            }
        }
        if (need_copy) {
            if (!CopyFileW(src_path.c_str(), dst_path.c_str(), FALSE)) {
                DWORD err = GetLastError();
                if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) continue;
            }
        }

        HMODULE m = LoadLibraryW(dst_path.c_str());
        if (!m || m == g_self_module) continue;
        wchar_t actual[MAX_PATH] = {};
        GetModuleFileNameW(m, actual, MAX_PATH);
        bool same_file = paths_equal_ci(actual, dst_path);
        bool hooked = same_file ? module_has_hooked_ngx_exports(m) : true;
        if (same_file && !hooked) {
            log_msg("Loaded clean unhooked NGXCore copy: '%s' (HMODULE=%p)", wide_to_utf8(actual).c_str(), m);
            return m;
        }
        if (same_file) FreeLibrary(m);
    }
    return nullptr;
}

HMODULE load_real_ngx_bypassing_hooks(const std::wstring& src_path) {
    if (src_path.empty() || paths_equal_ci(src_path, g_self_path)) return nullptr;
    DWORD attr = GetFileAttributesW(src_path.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) return nullptr;

    std::wstring ds_dir = get_parent_dir(src_path);
    if (!ds_dir.empty()) g_driverstore_dir = ds_dir;

    HMODULE m = LoadLibraryW(src_path.c_str());
    if (m && m != g_self_module) {
        wchar_t actual[MAX_PATH] = {};
        GetModuleFileNameW(m, actual, MAX_PATH);
        bool same_file = paths_equal_ci(actual, src_path);
        bool hooked = same_file ? module_has_hooked_ngx_exports(m) : true;
        if (same_file && !hooked) {
            log_msg("Loaded real NGXCore directly: '%s' (HMODULE=%p)", wide_to_utf8(actual).c_str(), m);
            return m;
        }
    }
    return load_clean_temp_copy(src_path);
}

HMODULE try_load_real_ngx_from_dir(const std::wstring& dir) {
    if (dir.empty()) return nullptr;
    const wchar_t* names[2] = { L"\\_nvngx.dll", L"\\nvngx.dll" };
    for (const wchar_t* nm : names) {
        HMODULE m = load_real_ngx_bypassing_hooks(dir + nm);
        if (m) return m;
    }
    return nullptr;
}

HMODULE ensure_real_nvngx() {
    if (g_real_nvngx) return g_real_nvngx;
    std::lock_guard<std::mutex> lk(g_real_mtx);
    if (g_real_nvngx) return g_real_nvngx;

    load_config_once();

    std::wstring dir;
    if (read_reg_wstring(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath", dir)) {
        g_real_nvngx = try_load_real_ngx_from_dir(dir);
    }
    if (!g_real_nvngx && read_reg_wstring(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath", dir)) {
        g_real_nvngx = try_load_real_ngx_from_dir(dir);
    }
    if (!g_real_nvngx && read_reg_wstring(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath", dir)) {
        g_real_nvngx = try_load_real_ngx_from_dir(dir);
    }

    if (!g_real_nvngx) {
        std::wstring best_path;
        FILETIME best_ft{};
        WIN32_FIND_DATAW fd{};
        HANDLE h = FindFirstFileW(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\nv*", &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                    std::wstring cand = std::wstring(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\") + fd.cFileName + L"\\_nvngx.dll";
                    WIN32_FILE_ATTRIBUTE_DATA fad{};
                    if (GetFileAttributesExW(cand.c_str(), GetFileExInfoStandard, &fad)) {
                        if (best_path.empty() || CompareFileTime(&fad.ftLastWriteTime, &best_ft) > 0) {
                            best_path = cand;
                            best_ft = fad.ftLastWriteTime;
                        }
                    }
                }
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
        if (!best_path.empty() && !paths_equal_ci(best_path, g_self_path)) {
            g_real_nvngx = load_real_ngx_bypassing_hooks(best_path);
        }
    }

    if (!g_real_nvngx) {
        g_real_nvngx = try_load_real_ngx_from_dir(L"C:\\Windows\\System32");
    }

    if (g_real_nvngx) {
        for (int i = 0; i < kNumExports; ++i) {
            g_real_export_ptrs[i] = reinterpret_cast<void*>(GetProcAddress(g_real_nvngx, kExportNames[i]));
        }
    } else {
        log_msg("ERROR: Failed to locate real system _nvngx.dll!");
    }
    return g_real_nvngx;
}

// =============================================================================
// 3. Global Model Loaders (Local / %LOCALAPPDATA%\OddDLSS Cache / Embedded / Auto-Extract)
// =============================================================================
std::string get_global_cache_dir_u8() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"ODD_DLSS_CACHE_DIR", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return wide_to_utf8(std::wstring(buf, n));
    n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return wide_to_utf8(std::wstring(buf, n) + L"\\OddDLSS");
    return wide_to_utf8(g_self_dir);
}

std::vector<std::string> find_stock_dlss_dll_candidates() {
    std::vector<std::wstring> raw;
    auto push_unique = [&](const std::wstring& p) {
        if (p.empty()) return;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return;
        for (const auto& ex : raw) {
            if (paths_equal_ci(ex, p)) return;
        }
        raw.push_back(p);
    };

    // 1. Already-loaded nvngx_dlss.dll in this process (game dir, subfolder, or DriverStore/OTA)
    if (HMODULE hm = GetModuleHandleW(L"nvngx_dlss.dll")) {
        wchar_t mpath[MAX_PATH] = {};
        if (GetModuleFileNameW(hm, mpath, MAX_PATH) > 0) push_unique(mpath);
    }
    // 2. Next to our nvngx.dll (and up to 5 parent dirs for OptiScaler\custom\ODD DLSS\dlss\nvngx.dll!)
    if (!g_self_dir.empty()) {
        std::wstring d = g_self_dir;
        for (int up = 0; up < 6 && !d.empty(); ++up) {
            push_unique(d + L"\\nvngx_dlss.dll");
            d = get_parent_dir(d);
        }
    }
    // 3. Next to game .exe
    {
        wchar_t epath[MAX_PATH] = {};
        if (GetModuleFileNameW(nullptr, epath, MAX_PATH) > 0) {
            std::wstring ed = get_parent_dir(epath);
            if (!ed.empty()) push_unique(ed + L"\\nvngx_dlss.dll");
        }
    }
    // 4. NGX PathListInfo search dirs passed by the game / OptiScaler
    {
        std::lock_guard<std::mutex> lk(g_init_ctx_mtx);
        for (const auto& d : g_ngx_search_dirs) push_unique(d + L"\\nvngx_dlss.dll");
    }
    // 5. NVIDIA OTA / NVIDIA App DLSS override cache (%ProgramData%\NVIDIA\NGX\models\dlss\versions\...\files\*)
    {
        wchar_t pd[MAX_PATH] = {};
        DWORD n = GetEnvironmentVariableW(L"ProgramData", pd, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            std::filesystem::path ota = std::filesystem::path(std::wstring(pd, n)) / L"NVIDIA" / L"NGX" / L"models" / L"dlss" / L"versions";
            std::error_code ec;
            if (std::filesystem::is_directory(ota, ec)) {
                std::vector<std::filesystem::path> vers;
                for (const auto& e : std::filesystem::directory_iterator(ota, ec)) {
                    if (e.is_directory(ec)) vers.push_back(e.path());
                }
                std::sort(vers.begin(), vers.end(), std::greater<>{}); // newest version first
                for (const auto& v : vers) {
                    std::filesystem::path fdir = v / L"files";
                    if (!std::filesystem::is_directory(fdir, ec)) continue;
                    for (const auto& fe : std::filesystem::directory_iterator(fdir, ec)) {
                        if (fe.is_regular_file(ec) && fe.file_size(ec) > 10 * 1024 * 1024) {
                            push_unique(fe.path().wstring());
                        }
                    }
                }
            }
        }
    }

    std::vector<std::string> out;
    out.reserve(raw.size());
    for (const auto& w : raw) out.push_back(wide_to_utf8(w));
    return out;
}

std::mutex g_model_m_mtx;
bool g_model_m_loaded = false;
bpm::ModelM g_model_m;

bool ensure_model_m_loaded() {
    std::lock_guard<std::mutex> lk(g_model_m_mtx);
    if (g_model_m_loaded) return true;

    load_config_once();
    std::string dll_dir_u8 = wide_to_utf8(g_self_dir);
    std::string cache_dir  = get_global_cache_dir_u8();
    std::string cache_path = cache_dir + "\\preset_m.bpm";

    std::vector<std::string> candidates;
    if (!g_cfg.weights_path_m.empty()) candidates.push_back(g_cfg.weights_path_m);
    candidates.push_back(dll_dir_u8 + "\\preset_m.bpm");
    if (cache_path != dll_dir_u8 + "\\preset_m.bpm") candidates.push_back(cache_path);

    for (const auto& p : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            std::string err;
            if (bpm::load_model(p, g_model_m, &err)) {
                g_model_m_loaded = true;
                log_msg("Loaded cached Preset M weights: %s", p.c_str());
                return true;
            }
            log_msg("Failed loading Preset M weights '%s': %s", p.c_str(), err.c_str());
        }
    }

    const uint8_t* ptr = nullptr;
    uint32_t sz = 0;
    if (load_rcdata(IDR_WEIGHTS_M, ptr, sz)) {
        std::vector<uint8_t> buf(ptr, ptr + sz);
        std::string err;
        if (bpm::load_bpm_buf(buf, g_model_m, &err)) {
            g_model_m_loaded = true;
            log_msg("Loaded embedded Preset M weights (%u bytes, SHA-256 verified)", sz);
            return true;
        }
        log_msg("ERROR: Failed parsing embedded Preset M weights: %s", err.c_str());
    }

    // One-time automatic local extraction from user's own nvngx_dlss.dll -> %LOCALAPPDATA%\OddDLSS\preset_m.bpm
    auto dlls = find_stock_dlss_dll_candidates();
    for (const auto& dlss_path : dlls) {
        log_msg("First-run auto-extract: scanning '%s' for Preset M weights...", dlss_path.c_str());
        std::string err;
        if (bpm::extract_preset_m_from_dll(dlss_path, cache_path, &err)) {
            if (bpm::load_model(cache_path, g_model_m, &err)) {
                g_model_m_loaded = true;
                log_msg("Auto-extracted and cached Preset M weights -> '%s' (one-time setup complete!)", cache_path.c_str());
                return true;
            }
        } else {
            log_msg("  Skipped '%s' for Preset M: %s", dlss_path.c_str(), err.c_str());
        }
    }

    log_msg("ERROR: Could not find or extract Preset M weights (make sure nvngx_dlss.dll 310.5+ is present)");
    return false;
}

std::mutex g_model_k_mtx;
bool g_model_k_loaded = false;
bool g_model_k_is_qat = true;
bpk::ModelK g_model_k;

bool ensure_model_k_loaded() {
    std::lock_guard<std::mutex> lk(g_model_k_mtx);
    if (g_model_k_loaded) return true;

    load_config_once();
    std::string dll_dir_u8 = wide_to_utf8(g_self_dir);
    std::string cache_dir  = get_global_cache_dir_u8();
    std::string cache_path = cache_dir + "\\preset_k.bpk";

    std::vector<std::string> candidates;
    if (!g_cfg.weights_path_k.empty()) candidates.push_back(g_cfg.weights_path_k);
    candidates.push_back(dll_dir_u8 + "\\preset_k_fp8_qat.bpk");
    candidates.push_back(dll_dir_u8 + "\\preset_k.bpk");
    if (cache_path != dll_dir_u8 + "\\preset_k.bpk") candidates.push_back(cache_path);

    for (const auto& p : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            std::string err;
            if (bpk::load_model_k(p, g_model_k, &err)) {
                g_model_k_loaded = true;
                g_model_k_is_qat = (p.find("qat") != std::string::npos || p.find("QAT") != std::string::npos);
                log_msg("Loaded cached Preset K weights: %s (qat=%d)", p.c_str(), int(g_model_k_is_qat));
                return true;
            }
            log_msg("Failed loading Preset K weights '%s': %s", p.c_str(), err.c_str());
        }
    }

    const uint8_t* ptr = nullptr;
    uint32_t sz = 0;
    if (load_rcdata(IDR_WEIGHTS_K_QAT, ptr, sz)) {
        std::vector<uint8_t> buf(ptr, ptr + sz);
        std::string err;
        if (bpk::load_model_k_buf(buf, g_model_k, &err)) {
            g_model_k_loaded = true;
            g_model_k_is_qat = true;
            log_msg("Loaded embedded Preset K FP8+QAT weights (%u bytes, SHA-256 verified)", sz);
            return true;
        }
        log_msg("ERROR: Failed parsing embedded Preset K weights: %s", err.c_str());
    }

    // One-time automatic local extraction from user's own nvngx_dlss.dll -> %LOCALAPPDATA%\OddDLSS\preset_k.bpk
    auto dlls = find_stock_dlss_dll_candidates();
    for (const auto& dlss_path : dlls) {
        log_msg("First-run auto-extract: scanning '%s' for Preset K weights...", dlss_path.c_str());
        std::string err;
        if (bpk::extract_preset_k_from_dll(dlss_path, cache_path, &err)) {
            if (bpk::load_model_k(cache_path, g_model_k, &err)) {
                g_model_k_loaded = true;
                g_model_k_is_qat = false;
                log_msg("Auto-extracted and cached Preset K weights -> '%s' (one-time setup complete!)", cache_path.c_str());
                return true;
            }
        } else {
            log_msg("  Skipped '%s' for Preset K: %s", dlss_path.c_str(), err.c_str());
        }
    }

    log_msg("ERROR: Could not find or extract Preset K weights (make sure nvngx_dlss.dll 310.1+ is present)");
    return false;
}

std::mutex g_model_l_mtx;
bool g_model_l_loaded = false;
bpl::ModelL g_model_l;

bool ensure_model_l_loaded() {
    std::lock_guard<std::mutex> lk(g_model_l_mtx);
    if (g_model_l_loaded) return true;

    load_config_once();
    std::string dll_dir_u8 = wide_to_utf8(g_self_dir);
    std::string cache_dir  = get_global_cache_dir_u8();
    std::string cache_path = cache_dir + "\\preset_l.bpl";

    std::vector<std::string> candidates;
    if (!g_cfg.weights_path_l.empty()) candidates.push_back(g_cfg.weights_path_l);
    candidates.push_back(dll_dir_u8 + "\\preset_l.bpl");
    if (cache_path != dll_dir_u8 + "\\preset_l.bpl") candidates.push_back(cache_path);

    for (const auto& p : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            std::string err;
            if (bpl::load_bpl(p, g_model_l, &err)) {
                g_model_l_loaded = true;
                log_msg("Loaded cached Preset L weights: %s", p.c_str());
                return true;
            }
            log_msg("Failed loading Preset L weights '%s': %s", p.c_str(), err.c_str());
        }
    }

    // One-time automatic local extraction from user's own nvngx_dlss.dll -> %LOCALAPPDATA%\OddDLSS\preset_l.bpl
    auto dlls = find_stock_dlss_dll_candidates();
    for (const auto& dlss_path : dlls) {
        log_msg("First-run auto-extract: scanning '%s' for Preset L weights...", dlss_path.c_str());
        std::string err;
        if (bpl::extract_preset_l_from_dll(dlss_path, cache_path, &err)) {
            if (bpl::load_bpl(cache_path, g_model_l, &err)) {
                g_model_l_loaded = true;
                log_msg("Auto-extracted and cached Preset L weights -> '%s' (one-time setup complete!)", cache_path.c_str());
                return true;
            }
        } else {
            log_msg("  Skipped '%s' for Preset L: %s", dlss_path.c_str(), err.c_str());
        }
    }

    log_msg("ERROR: Could not find or extract Preset L weights (make sure nvngx_dlss.dll 310.5+ is present)");
    return false;
}

// =============================================================================
// 4. Parameter Helpers & Direct Snippet Bridges (nvngx_dlss.dll / nvngx_dlssg.dll)
// =============================================================================
ID3D12Resource* get_param_res(const NVSDK_NGX_Parameter* p, const char* name) {
    if (!p) return nullptr;
    ID3D12Resource* r = nullptr;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &r)) && r) return r;
    void* vp = nullptr;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &vp)) && vp) return reinterpret_cast<ID3D12Resource*>(vp);
    return nullptr;
}

ID3D11Resource* get_param_res_d3d11(const NVSDK_NGX_Parameter* p, const char* name) {
    if (!p) return nullptr;
    ID3D11Resource* r = nullptr;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &r)) && r) return r;
    void* vp = nullptr;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &vp)) && vp) return reinterpret_cast<ID3D11Resource*>(vp);
    return nullptr;
}

const NVSDK_NGX_Resource_VK* get_param_res_vk(const NVSDK_NGX_Parameter* p, const char* name) {
    if (!p) return nullptr;
    void* vp = nullptr;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &vp)) && vp) return reinterpret_cast<const NVSDK_NGX_Resource_VK*>(vp);
    return nullptr;
}

unsigned int get_param_ui(const NVSDK_NGX_Parameter* p, const char* name, unsigned int def_val) {
    if (!p) return def_val;
    unsigned int u = 0;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &u))) return u;
    int i = 0;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &i))) return unsigned(i);
    return def_val;
}

int get_param_i(const NVSDK_NGX_Parameter* p, const char* name, int def_val) {
    if (!p) return def_val;
    int i = 0;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &i))) return i;
    unsigned int u = 0;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &u))) return int(u);
    return def_val;
}

float get_param_f(const NVSDK_NGX_Parameter* p, const char* name, float def_val) {
    if (!p) return def_val;
    float f = 0.0f;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &f))) return f;
    double d = 0.0;
    if (NVSDK_NGX_SUCCEED(p->Get(name, &d))) return float(d);
    return def_val;
}

static std::wstring get_game_exe_dir() {
    wchar_t exe_path[MAX_PATH] = {};
    if (GetModuleFileNameW(nullptr, exe_path, MAX_PATH) == 0) return L"";
    return get_parent_dir(exe_path);
}

static HMODULE find_and_load_snippet(const wchar_t* filename, std::wstring& out_path) {
    if (HMODULE already = GetModuleHandleW(filename)) {
        wchar_t p[MAX_PATH] = {};
        if (GetModuleFileNameW(already, p, MAX_PATH) > 0) out_path = p;
        return already;
    }
    std::vector<std::wstring> cands;
    {
        std::lock_guard<std::mutex> lk(g_init_ctx_mtx);
        for (const auto& d : g_ngx_search_dirs) {
            if (!d.empty()) cands.push_back(d + L"\\" + filename);
        }
    }
    std::wstring exe_dir = get_game_exe_dir();
    if (!exe_dir.empty()) cands.push_back(exe_dir + L"\\" + filename);
    if (!g_self_dir.empty()) {
        cands.push_back(g_self_dir + L"\\" + filename);
        cands.push_back(g_self_dir + L"\\..\\" + filename);
    }
    if (!g_driverstore_dir.empty()) {
        cands.push_back(g_driverstore_dir + L"\\" + filename);
        cands.push_back(g_driverstore_dir + L"\\ngx-builtins\\" + filename);
    }
    for (const auto& p : cands) {
        DWORD attr = GetFileAttributesW(p.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
            if (HMODULE m = LoadLibraryW(p.c_str())) {
                out_path = p;
                return m;
            }
        }
    }
    return nullptr;
}

static unsigned long long get_saved_app_id() {
    std::lock_guard<std::mutex> lk(g_init_ctx_mtx);
    return g_last_app_id ? g_last_app_id : 231313132ull;
}

static std::wstring get_saved_app_data_path() {
    std::lock_guard<std::mutex> lk(g_init_ctx_mtx);
    if (!g_last_app_data_path.empty()) return g_last_app_data_path;
    wchar_t tmp_dir[MAX_PATH] = {};
    GetTempPathW(MAX_PATH, tmp_dir);
    return tmp_dir;
}

struct DirectDlssSnippet {
    using PFN_D12_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
        unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
    using PFN_D12_PopParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    using PFN_D12_Create = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_D12_Eval = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
    using PFN_D12_Release = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
    using PFN_D12_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D12Device*);

    using PFN_D11_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
        unsigned long long, const wchar_t*, ID3D11Device*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
    using PFN_D11_PopParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    using PFN_D11_Create = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D11DeviceContext*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_D11_Eval = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D11DeviceContext*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
    using PFN_D11_Release = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
    using PFN_D11_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D11Device*);

    using PFN_VK_Init_Ext2 = NVSDK_NGX_Result (NVSDK_CONV*)(
        unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
        PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
    using PFN_VK_PopParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    using PFN_VK_Create = NVSDK_NGX_Result (NVSDK_CONV*)(
        VkCommandBuffer, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_VK_Create1 = NVSDK_NGX_Result (NVSDK_CONV*)(
        VkDevice, VkCommandBuffer, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_VK_Eval = NVSDK_NGX_Result (NVSDK_CONV*)(
        VkCommandBuffer, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
    using PFN_VK_Release = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
    using PFN_VK_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(VkDevice);

    std::mutex mtx;
    HMODULE mod = nullptr;
    ID3D12Device* inited_d12 = nullptr;
    ID3D11Device* inited_d11 = nullptr;
    VkDevice      inited_vk  = VK_NULL_HANDLE;

    PFN_D12_Init_Ext  Init_Ext = nullptr;
    PFN_D12_PopParams PopulateParameters = nullptr;
    PFN_D12_Create    CreateFeature = nullptr;
    PFN_D12_Eval      EvaluateFeature = nullptr;
    PFN_D12_Release   ReleaseFeature = nullptr;
    PFN_D12_Shutdown1 Shutdown1 = nullptr;

    PFN_D11_Init_Ext  D11_Init_Ext = nullptr;
    PFN_D11_PopParams D11_PopulateParameters = nullptr;
    PFN_D11_Create    D11_CreateFeature = nullptr;
    PFN_D11_Eval      D11_EvaluateFeature = nullptr;
    PFN_D11_Release   D11_ReleaseFeature = nullptr;
    PFN_D11_Shutdown1 D11_Shutdown1 = nullptr;

    PFN_VK_Init_Ext2  VK_Init_Ext2 = nullptr;
    PFN_VK_PopParams  VK_PopulateParameters = nullptr;
    PFN_VK_Create     VK_CreateFeature = nullptr;
    PFN_VK_Create1    VK_CreateFeature1 = nullptr;
    PFN_VK_Eval       VK_EvaluateFeature = nullptr;
    PFN_VK_Release    VK_ReleaseFeature = nullptr;
    PFN_VK_Shutdown1  VK_Shutdown1 = nullptr;

    bool ensure_module_locked() {
        if (mod) return true;
        std::wstring loaded_path;
        mod = find_and_load_snippet(L"nvngx_dlss.dll", loaded_path);
        if (!mod) return false;
        log_msg("Loaded direct real DLSS snippet: %s", wide_to_utf8(loaded_path).c_str());

        Init_Ext           = reinterpret_cast<PFN_D12_Init_Ext>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Init_Ext"));
        PopulateParameters = reinterpret_cast<PFN_D12_PopParams>(GetProcAddress(mod, "NVSDK_NGX_D3D12_PopulateParameters_Impl"));
        CreateFeature      = reinterpret_cast<PFN_D12_Create>(GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature"));
        EvaluateFeature    = reinterpret_cast<PFN_D12_Eval>(GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature"));
        ReleaseFeature     = reinterpret_cast<PFN_D12_Release>(GetProcAddress(mod, "NVSDK_NGX_D3D12_ReleaseFeature"));
        Shutdown1          = reinterpret_cast<PFN_D12_Shutdown1>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Shutdown1"));

        D11_Init_Ext           = reinterpret_cast<PFN_D11_Init_Ext>(GetProcAddress(mod, "NVSDK_NGX_D3D11_Init_Ext"));
        D11_PopulateParameters = reinterpret_cast<PFN_D11_PopParams>(GetProcAddress(mod, "NVSDK_NGX_D3D11_PopulateParameters_Impl"));
        D11_CreateFeature      = reinterpret_cast<PFN_D11_Create>(GetProcAddress(mod, "NVSDK_NGX_D3D11_CreateFeature"));
        D11_EvaluateFeature    = reinterpret_cast<PFN_D11_Eval>(GetProcAddress(mod, "NVSDK_NGX_D3D11_EvaluateFeature"));
        D11_ReleaseFeature     = reinterpret_cast<PFN_D11_Release>(GetProcAddress(mod, "NVSDK_NGX_D3D11_ReleaseFeature"));
        D11_Shutdown1          = reinterpret_cast<PFN_D11_Shutdown1>(GetProcAddress(mod, "NVSDK_NGX_D3D11_Shutdown1"));

        VK_Init_Ext2           = reinterpret_cast<PFN_VK_Init_Ext2>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_Init_Ext2"));
        VK_PopulateParameters  = reinterpret_cast<PFN_VK_PopParams>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_PopulateParameters_Impl"));
        VK_CreateFeature       = reinterpret_cast<PFN_VK_Create>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_CreateFeature"));
        VK_CreateFeature1      = reinterpret_cast<PFN_VK_Create1>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_CreateFeature1"));
        VK_EvaluateFeature     = reinterpret_cast<PFN_VK_Eval>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_EvaluateFeature"));
        VK_ReleaseFeature      = reinterpret_cast<PFN_VK_Release>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_ReleaseFeature"));
        VK_Shutdown1           = reinterpret_cast<PFN_VK_Shutdown1>(GetProcAddress(mod, "NVSDK_NGX_VULKAN_Shutdown1"));
        return true;
    }

    bool ensure_ready(ID3D12Device* dev, const NVSDK_NGX_Parameter* params) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!dev || !ensure_module_locked()) return false;
        if (!Init_Ext || !CreateFeature || !EvaluateFeature || !ReleaseFeature) return false;
        if (inited_d12 != dev) {
            std::wstring adp = get_saved_app_data_path();
            NVSDK_NGX_Result r = Init_Ext(get_saved_app_id(), adp.c_str(), dev, NVSDK_NGX_Version_API, params);
            if (NVSDK_NGX_FAILED(r)) return false;
            inited_d12 = dev;
        }
        return true;
    }

    bool ensure_ready_d3d11(ID3D11Device* dev, const NVSDK_NGX_Parameter* params) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!dev || !ensure_module_locked()) return false;
        if (!D11_Init_Ext || !D11_CreateFeature || !D11_EvaluateFeature || !D11_ReleaseFeature) return false;
        if (inited_d11 != dev) {
            std::wstring adp = get_saved_app_data_path();
            NVSDK_NGX_Result r = D11_Init_Ext(get_saved_app_id(), adp.c_str(), dev, NVSDK_NGX_Version_API, params);
            if (NVSDK_NGX_FAILED(r)) return false;
            inited_d11 = dev;
        }
        return true;
    }

    bool ensure_ready_vulkan(const VkDeviceContext& ctx, const NVSDK_NGX_Parameter* params) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!ctx.inst || !ctx.pd || !ctx.dev || !ensure_module_locked()) return false;
        if (!VK_Init_Ext2 || (!VK_CreateFeature && !VK_CreateFeature1) || !VK_EvaluateFeature || !VK_ReleaseFeature) return false;
        if (inited_vk != ctx.dev) {
            std::wstring adp = get_saved_app_data_path();
            NVSDK_NGX_Result r = VK_Init_Ext2(get_saved_app_id(), adp.c_str(), ctx.inst, ctx.pd, ctx.dev,
                                              ctx.gipa, ctx.gdpa, NVSDK_NGX_Version_API, params);
            if (NVSDK_NGX_FAILED(r)) return false;
            inited_vk = ctx.dev;
        }
        return true;
    }

    void shutdown_device(ID3D12Device* dev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (inited_d12 && (!dev || inited_d12 == dev)) {
            if (Shutdown1) Shutdown1(inited_d12);
            inited_d12 = nullptr;
        }
    }

    void shutdown_device_d3d11(ID3D11Device* dev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (inited_d11 && (!dev || inited_d11 == dev)) {
            if (D11_Shutdown1) D11_Shutdown1(inited_d11);
            inited_d11 = nullptr;
        }
    }

    void shutdown_device_vulkan(VkDevice dev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (inited_vk && (!dev || inited_vk == dev)) {
            if (VK_Shutdown1) VK_Shutdown1(inited_vk);
            inited_vk = VK_NULL_HANDLE;
        }
    }
};
DirectDlssSnippet g_direct_dlss;

struct DirectDlssgSnippet {
    using PFN_D12_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
        unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
    using PFN_D12_PopParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    using PFN_D12_Create = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_D12_Eval = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
    using PFN_D12_Release = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
    using PFN_D12_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D12Device*);

    std::mutex mtx;
    HMODULE mod = nullptr;
    ID3D12Device* inited_d12 = nullptr;
    PFN_D12_Init_Ext  Init_Ext = nullptr;
    PFN_D12_PopParams PopulateParameters = nullptr;
    PFN_D12_Create    CreateFeature = nullptr;
    PFN_D12_Eval      EvaluateFeature = nullptr;
    PFN_D12_Release   ReleaseFeature = nullptr;
    PFN_D12_Shutdown1 Shutdown1 = nullptr;

    bool ensure_ready(ID3D12Device* dev, const NVSDK_NGX_Parameter* params) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!dev) return false;
        if (!mod) {
            std::wstring loaded_path;
            mod = find_and_load_snippet(L"nvngx_dlssg.dll", loaded_path);
            if (!mod) return false;
            log_msg("Loaded direct real DLSS-G snippet: %s", wide_to_utf8(loaded_path).c_str());
            Init_Ext           = reinterpret_cast<PFN_D12_Init_Ext>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Init_Ext"));
            PopulateParameters = reinterpret_cast<PFN_D12_PopParams>(GetProcAddress(mod, "NVSDK_NGX_D3D12_PopulateParameters_Impl"));
            CreateFeature      = reinterpret_cast<PFN_D12_Create>(GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature"));
            EvaluateFeature    = reinterpret_cast<PFN_D12_Eval>(GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature"));
            ReleaseFeature     = reinterpret_cast<PFN_D12_Release>(GetProcAddress(mod, "NVSDK_NGX_D3D12_ReleaseFeature"));
            Shutdown1          = reinterpret_cast<PFN_D12_Shutdown1>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Shutdown1"));
            if (!Init_Ext || !CreateFeature || !EvaluateFeature || !ReleaseFeature) {
                mod = nullptr;
                return false;
            }
        }
        if (inited_d12 != dev) {
            std::wstring adp = get_saved_app_data_path();
            NVSDK_NGX_Result r = Init_Ext(get_saved_app_id(), adp.c_str(), dev, NVSDK_NGX_Version_API, params);
            if (NVSDK_NGX_FAILED(r)) return false;
            inited_d12 = dev;
        }
        return true;
    }

    void shutdown_device(ID3D12Device* dev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (inited_d12 && (!dev || inited_d12 == dev)) {
            if (Shutdown1) Shutdown1(inited_d12);
            inited_d12 = nullptr;
        }
    }
};
DirectDlssgSnippet g_direct_dlssg;
std::mutex g_dlssg_mtx;
std::unordered_set<const NVSDK_NGX_Handle*> g_direct_dlssg_handles;

struct DirectDlssdSnippet {
    using PFN_D12_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
        unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
    using PFN_D12_PopParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter*);
    using PFN_D12_Create = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PFN_D12_Eval = NVSDK_NGX_Result (NVSDK_CONV*)(
        ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
    using PFN_D12_Release = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
    using PFN_D12_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D12Device*);

    std::mutex mtx;
    HMODULE mod = nullptr;
    ID3D12Device* inited_d12 = nullptr;
    PFN_D12_Init_Ext  Init_Ext = nullptr;
    PFN_D12_PopParams PopulateParameters = nullptr;
    PFN_D12_Create    CreateFeature = nullptr;
    PFN_D12_Eval      EvaluateFeature = nullptr;
    PFN_D12_Release   ReleaseFeature = nullptr;
    PFN_D12_Shutdown1 Shutdown1 = nullptr;

    bool ensure_ready(ID3D12Device* dev, const NVSDK_NGX_Parameter* params) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!dev) return false;
        if (!mod) {
            std::wstring loaded_path;
            mod = find_and_load_snippet(L"nvngx_dlssd.dll", loaded_path);
            if (!mod) return false;
            log_msg("Loaded direct DLSSD snippet: %s", wide_to_utf8(loaded_path).c_str());
            Init_Ext           = reinterpret_cast<PFN_D12_Init_Ext>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Init_Ext"));
            PopulateParameters = reinterpret_cast<PFN_D12_PopParams>(GetProcAddress(mod, "NVSDK_NGX_D3D12_PopulateParameters_Impl"));
            CreateFeature      = reinterpret_cast<PFN_D12_Create>(GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature"));
            EvaluateFeature    = reinterpret_cast<PFN_D12_Eval>(GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature"));
            ReleaseFeature     = reinterpret_cast<PFN_D12_Release>(GetProcAddress(mod, "NVSDK_NGX_D3D12_ReleaseFeature"));
            Shutdown1          = reinterpret_cast<PFN_D12_Shutdown1>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Shutdown1"));
            if (!Init_Ext || !CreateFeature || !EvaluateFeature || !ReleaseFeature) {
                mod = nullptr;
                return false;
            }
        }
        if (inited_d12 != dev) {
            std::wstring adp = get_saved_app_data_path();
            NVSDK_NGX_Result r = Init_Ext(get_saved_app_id(), adp.c_str(), dev, NVSDK_NGX_Version_API, params);
            if (NVSDK_NGX_FAILED(r)) return false;
            inited_d12 = dev;
        }
        return true;
    }

    void shutdown_device(ID3D12Device* dev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (inited_d12 && (!dev || inited_d12 == dev)) {
            if (Shutdown1) Shutdown1(inited_d12);
            inited_d12 = nullptr;
        }
    }
};
DirectDlssdSnippet g_direct_dlssd;
std::mutex g_dlssd_mtx;
std::unordered_set<const NVSDK_NGX_Handle*> g_direct_dlssd_handles;

// =============================================================================
// 5. Preset N/O Routing, Scoped Sanitizer, and D3D12/D3D11 Feature Instances
// =============================================================================
struct PresetDecision {
    unsigned int preset = 0;
    int pq = -1;
    bool should_intercept = false;
    EngineMode mode = EngineMode::PresetM_Exact;
};

static PresetDecision evaluate_preset_decision(const NVSDK_NGX_Parameter* p) {
    load_config_once();
    PresetDecision d{};
    d.pq = get_param_i(p, NVSDK_NGX_Parameter_PerfQualityValue, -1);
    const char* key = nullptr;
    switch (d.pq) {
        case NVSDK_NGX_PerfQuality_Value_MaxPerf:          key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance;      break;
        case NVSDK_NGX_PerfQuality_Value_Balanced:         key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced;         break;
        case NVSDK_NGX_PerfQuality_Value_MaxQuality:       key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality;          break;
        case NVSDK_NGX_PerfQuality_Value_UltraQuality:     key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality;     break;
        case NVSDK_NGX_PerfQuality_Value_UltraPerformance: key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance; break;
        case NVSDK_NGX_PerfQuality_Value_DLAA:             key = NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA;             break;
        default: break;
    }
    if (key) d.preset = get_param_ui(p, key, 0u) & 0x7FFFFFFFu;
    if (d.preset == 0u) {
        const char* all_keys[6] = {
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
        };
        for (const char* k : all_keys) {
            unsigned int v = get_param_ui(p, k, 0u) & 0x7FFFFFFFu;
            if (v == kPresetAEnum || v == kPresetBEnum || v == kPresetCEnum ||
                v == kPresetNEnum || v == kPresetOEnum ||
                (is_optiscaler_custom_provider() && v == kPresetLEnum)) {
                d.preset = v;
                break;
            }
        }
    }

    // 1. OptiScaler Custom Upscaler Mode (custom\ODD DLSS\dlss\nvngx.dll):
    //    Uses the exact preset selected in OptiScaler's PLUGINS -> ODD DLSS tab (0..4) directly!
    const bool custom_prov = is_optiscaler_custom_provider();
    const int32_t pidx = g_opti_preset_idx.load(std::memory_order_relaxed);
    if (custom_prov && pidx >= 0 && pidx <= 4) {
        d.should_intercept = true;
        d.mode = opti_preset_idx_to_mode(pidx);
        return d;
    }

    // 2. Follow OptiScaler Render Preset (custom mode pidx == 5) or Legacy drop-in nvngx.dll mode
    auto match_preset = [&](unsigned int pr, EngineMode& out_m) -> bool {
        if (pr == kPresetAEnum && g_cfg.preset_a_mode != EngineMode::Off) { out_m = g_cfg.preset_a_mode; return true; }
        if (pr == kPresetBEnum && g_cfg.preset_b_mode != EngineMode::Off) { out_m = g_cfg.preset_b_mode; return true; }
        if (pr == kPresetCEnum && g_cfg.preset_c_mode != EngineMode::Off) { out_m = g_cfg.preset_c_mode; return true; }
        if (pr == kPresetNEnum && g_cfg.preset_n_mode != EngineMode::Off) { out_m = g_cfg.preset_n_mode; return true; }
        if (pr == kPresetOEnum && g_cfg.preset_o_mode != EngineMode::Off) { out_m = g_cfg.preset_o_mode; return true; }
        if (custom_prov && pr == kPresetLEnum) { out_m = EngineMode::PresetL_Exact; return true; }
        if (custom_prov && pr == kPresetMEnum) { out_m = EngineMode::PresetM_Exact; return true; }
        if (custom_prov && pr == kPresetKEnum) { out_m = EngineMode::PresetK_Fast;  return true; }
        return false;
    };

    if (g_cfg.trigger_mode == TriggerMode::Always || custom_prov) {
        d.should_intercept = true;
        EngineMode matched = EngineMode::Off;
        if (match_preset(d.preset, matched)) {
            d.mode = matched;
        } else if (g_cfg.preset_a_mode != EngineMode::Off) {
            d.mode = g_cfg.preset_a_mode;
        } else if (g_cfg.preset_n_mode != EngineMode::Off) {
            d.mode = g_cfg.preset_n_mode;
        } else {
            d.should_intercept = false;
        }
    } else {
        EngineMode matched = EngineMode::Off;
        if (match_preset(d.preset, matched)) {
            d.should_intercept = true;
            d.mode = matched;
        }
    }
    return d;
}

// Temporarily map Preset A (1) -> Stock K (11), Preset N (14) -> Stock M (13), Preset O (15) -> Stock K (11)
// while calling real NGXCore / DirectDlssSnippet CreateFeature so:
//   (1) Stock nvngx_dlss.dll never fails on Preset 1/14/15
//   (2) Switching presets live in OptiScaler compares Preset N/O <-> Real M and Preset A <-> Real K!
struct ScopedPresetSanitizer {
    NVSDK_NGX_Parameter* params = nullptr;
    struct SavedEntry { const char* key; unsigned int val; };
    std::vector<SavedEntry> saved;

    ScopedPresetSanitizer(NVSDK_NGX_Parameter* p, bool should_intercept) : params(p) {
        if (!p || !should_intercept) return;
        const char* keys[6] = {
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
            NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
        };
        for (const char* k : keys) {
            unsigned int u = 0;
            if (NVSDK_NGX_SUCCEED(p->Get(k, &u))) {
                unsigned int um = u & 0x7FFFFFFFu;
                if (um == kPresetAEnum || um == kPresetBEnum || um == kPresetCEnum || um == kPresetNEnum || um == kPresetOEnum) {
                    saved.push_back({ k, u });
                    EngineMode m = (um == kPresetNEnum) ? g_cfg.preset_n_mode
                                 : (um == kPresetOEnum) ? g_cfg.preset_o_mode
                                 : (um == kPresetBEnum) ? g_cfg.preset_b_mode
                                 : (um == kPresetCEnum) ? g_cfg.preset_c_mode : g_cfg.preset_a_mode;
                    unsigned int stock_pr = engine_is_preset_l(m) ? kPresetLEnum
                                          : engine_is_preset_m(m) ? kPresetMEnum : kPresetKEnum;
                    p->Set(k, (u & 0x80000000u) | stock_pr);
                }
            }
        }
    }
    ~ScopedPresetSanitizer() {
        if (!params) return;
        for (const auto& e : saved) params->Set(e.key, e.val);
    }
};

static void log_preset_hints(const char* api_tag, const NVSDK_NGX_Parameter* p, const PresetDecision& pd) {
    log_msg("PresetHints(%s): PQ=%d DLAA=%u UQ=%u Q=%u B=%u P=%u UP=%u -> chosen=%u intercept=%d (%s)",
            api_tag, pd.pq,
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, 0u),
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality, 0u),
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, 0u),
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, 0u),
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, 0u),
            get_param_ui(p, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, 0u),
            pd.preset, int(pd.should_intercept),
            pd.should_intercept ? engine_mode_name(pd.mode) : "STOCK");
}

static GpuArch detect_gpu_arch_nvapi(std::string& out_name) {
    out_name.clear();
    HMODULE nv = GetModuleHandleW(L"nvapi64.dll");
    if (!nv) nv = LoadLibraryW(L"nvapi64.dll");
    if (!nv) return GpuArch::Unknown;

    using PFN_QueryInterface = void* (__cdecl*)(uint32_t);
    using PFN_Initialize = int32_t (__cdecl*)(void);
    using PFN_EnumPhys = int32_t (__cdecl*)(void**, uint32_t*);
    using PFN_GetFullName = int32_t (__cdecl*)(void*, char[64]);
    using PFN_GetPCI = int32_t (__cdecl*)(void*, uint32_t*, uint32_t*, uint32_t*, uint32_t*);
    struct NvGpuArchInfo {
        uint32_t version;
        uint32_t architecture;
        uint32_t implementation;
        uint32_t revision;
    };
    using PFN_GetArchInfo = int32_t (__cdecl*)(void*, NvGpuArchInfo*);

    auto qi = reinterpret_cast<PFN_QueryInterface>(GetProcAddress(nv, "nvapi_QueryInterface"));
    if (!qi) return GpuArch::Unknown;

    auto NvInit      = reinterpret_cast<PFN_Initialize>(qi(0x0150E828u));
    auto EnumPhys    = reinterpret_cast<PFN_EnumPhys>(qi(0xE5AC921Fu));
    auto GetFullName = reinterpret_cast<PFN_GetFullName>(qi(0xCEEE8E9Fu));
    auto GetPCI      = reinterpret_cast<PFN_GetPCI>(qi(0x2DDFB66Eu));
    auto GetArchInfo = reinterpret_cast<PFN_GetArchInfo>(qi(0xD8265D24u));
    if (!NvInit || !EnumPhys || NvInit() != 0) return GpuArch::Unknown;

    void* gpus[64]{};
    uint32_t cnt = 0;
    if (EnumPhys(gpus, &cnt) != 0 || cnt == 0 || !gpus[0]) return GpuArch::Unknown;

    if (GetFullName) {
        char nm[64]{};
        if (GetFullName(gpus[0], nm) == 0 && nm[0]) out_name = nm;
    }

    if (GetArchInfo) {
        NvGpuArchInfo info{};
        info.version = static_cast<uint32_t>(sizeof(info)) | (2u << 16);
        int32_t st = GetArchInfo(gpus[0], &info);
        if (st != 0) {
            info = {};
            info.version = static_cast<uint32_t>(sizeof(info)) | (1u << 16);
            st = GetArchInfo(gpus[0], &info);
        }
        if (st == 0) {
            if (info.architecture == 0x00000190u) return GpuArch::SM89;  // NV_GPU_ARCHITECTURE_AD100 (Ada)
            if (info.architecture >= 0x000001B0u) return GpuArch::SM120; // NV_GPU_ARCHITECTURE_GB200+ (Blackwell)
        }
    }

    if (GetPCI) {
        uint32_t pci_dev = 0, subsys = 0, rev = 0, ext_dev = 0;
        if (GetPCI(gpus[0], &pci_dev, &subsys, &rev, &ext_dev) == 0) {
            uint32_t device_id = (pci_dev >> 16) & 0xFFFFu;
            if (device_id >= 0x2680u && device_id <= 0x28FFu) return GpuArch::SM89;
            if (device_id >= 0x2B00u && device_id <= 0x2FFFu) return GpuArch::SM120;
        }
    }
    return GpuArch::Unknown;
}

struct CubinCandidate {
    GpuArch arch;
    int res_id;
};

static int cubin_res_id_for(EngineMode mode, GpuArch arch) {
    if (engine_is_preset_l(mode)) {
        if (arch == GpuArch::SM89) {
            return (mode == EngineMode::PresetL_Fast) ? IDR_CUBIN_L_FAST_SM89 : IDR_CUBIN_L_EXACT_SM89;
        }
        return (mode == EngineMode::PresetL_Fast) ? IDR_CUBIN_L_FAST_SM120 : IDR_CUBIN_L_EXACT_SM120;
    }
    if (engine_is_preset_m(mode)) {
        if (arch == GpuArch::SM89) {
            return (mode == EngineMode::PresetM_Fast) ? IDR_CUBIN_M_FAST_SM89 : IDR_CUBIN_M_EXACT_SM89;
        }
        return (mode == EngineMode::PresetM_Fast) ? IDR_CUBIN_M_FAST_SM120 : IDR_CUBIN_M_EXACT_SM120;
    }
    return (arch == GpuArch::SM89) ? IDR_CUBIN_K_FP8_SM89 : IDR_CUBIN_K_FP8_SM120;
}

static int get_cubin_candidates(EngineMode mode, GpuArch preferred, CubinCandidate out[2]) {
    if (preferred == GpuArch::SM89) {
        out[0] = { GpuArch::SM89,  cubin_res_id_for(mode, GpuArch::SM89) };
        out[1] = { GpuArch::SM120, cubin_res_id_for(mode, GpuArch::SM120) };
        return 2;
    }
    out[0] = { GpuArch::SM120, cubin_res_id_for(mode, GpuArch::SM120) };
    out[1] = { GpuArch::SM89,  cubin_res_id_for(mode, GpuArch::SM89) };
    return 2;
}

struct DlssD3D12Instance {
    NVSDK_NGX_Handle* handle = nullptr;
    bool owns_synthetic_handle = false;
    bool uses_direct_snippet = false;
    ID3D12Device* dev = nullptr;
    int max_rw = 0, max_rh = 0, ow = 0, oh = 0;
    int create_flags = 0;
    bool preset_intercept = false;
    unsigned int requested_preset = 0;
    EngineMode mode = EngineMode::PresetM_Exact;
    GpuArch active_arch = GpuArch::Unknown;

    bool is_hdr = true;
    bool mv_low_res = true;
    bool mv_jittered = false;
    bool depth_inverted = true;
    bool auto_exposure = false;

    std::unique_ptr<bpm::NvapiCubinPipeline>  pipe_m;
    std::unique_ptr<bpk::NvapiKPipeline>      pipe_k;
    std::unique_ptr<bpl::NvapiCubinPipelineL> pipe_l;
    bool init_attempted = false;
    int frame_idx = 0;
    bool last_was_blackwell = false;

    bool init_runtime(ID3D12Device* device, int rw, int rh, int out_w, int out_h) {
        if (device && dev && dev != device) {
            log_msg("D3D12 device changed (%p -> %p); recreating pipeline", dev, device);
            destroy();
        }
        dev = device;
        if (engine_is_preset_l(mode)) {
            if (!bpl::NvapiCubinApiL::get().available()) return false;
            if (pipe_l) return pipe_l->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_l_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpl::NvapiCubinPipelineL>();
                if (p->init(dev, g_model_l, cdata, csize) && p->ensure_resolution(rw, rh, out_w, out_h)) {
                    pipe_l = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D12 Preset L pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D12", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D12 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        } else if (engine_is_preset_m(mode)) {
            if (!bpm::NvapiCubinApi::get().available()) return false;
            if (pipe_m) return pipe_m->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_m_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpm::NvapiCubinPipeline>();
                if (p->init(dev, g_model_m, rw, rh, out_w, out_h, cdata, csize)) {
                    pipe_m = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D12 Preset M pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D12", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D12 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        } else {
            if (!bpk::NvapiCubinApi::get().available()) return false;
            if (pipe_k) return pipe_k->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_k_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            const bool fast_k = (mode == EngineMode::PresetK_Fast);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpk::NvapiKPipeline>();
                // QAT weights already have SmoothQuant + GPTQ baked in -> apply_fp8_heuristics = !g_model_k_is_qat
                if (p->init(dev, g_model_k, rw, rh, out_w, out_h, cdata, csize,
                            /*use_fp8=*/true, /*use_fast_l_tex=*/false, /*apply_fp8_heuristics=*/!g_model_k_is_qat,
                            /*use_l_quad_tex=*/false, /*fast_mode=*/fast_k)) {
                    pipe_k = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D12 Preset K FP8 pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D12", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D12 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        }
    }

    void destroy() {
        if (pipe_m) { pipe_m->destroy(); pipe_m.reset(); }
        if (pipe_k) { pipe_k->destroy(); pipe_k.reset(); }
        if (pipe_l) { pipe_l->destroy(); pipe_l.reset(); }
        init_attempted = false;
    }
};

struct DlssD3D11Instance {
    NVSDK_NGX_Handle* handle = nullptr;
    bool owns_synthetic_handle = false;
    bool uses_direct_snippet = false;
    ID3D11Device* dev = nullptr;
    int max_rw = 0, max_rh = 0, ow = 0, oh = 0;
    int create_flags = 0;
    bool preset_intercept = false;
    unsigned int requested_preset = 0;
    EngineMode mode = EngineMode::PresetM_Exact;
    GpuArch active_arch = GpuArch::Unknown;

    bool is_hdr = true;
    bool mv_low_res = true;
    bool mv_jittered = false;
    bool depth_inverted = true;
    bool auto_exposure = false;

    std::unique_ptr<bpm::NvapiD3D11CubinPipeline>  pipe_m;
    std::unique_ptr<bpk::NvapiD3D11KPipeline>      pipe_k;
    std::unique_ptr<bpl::NvapiD3D11CubinPipelineL> pipe_l;
    bool init_attempted = false;
    int frame_idx = 0;
    bool last_was_blackwell = false;

    bool init_runtime(ID3D11Device* device, int rw, int rh, int out_w, int out_h) {
        if (device && dev && dev != device) {
            log_msg("D3D11 device changed (%p -> %p); recreating pipeline", dev, device);
            destroy();
        }
        dev = device;
        if (engine_is_preset_l(mode)) {
            if (!bpl::NvapiD3D11CubinApiL::get().available()) return false;
            if (pipe_l) return pipe_l->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_l_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpl::NvapiD3D11CubinPipelineL>();
                if (p->init(dev, g_model_l, cdata, csize) && p->ensure_resolution(rw, rh, out_w, out_h)) {
                    pipe_l = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D11 Preset L pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D11", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D11 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        } else if (engine_is_preset_m(mode)) {
            if (!bpm::NvapiD3D11CubinApi::get().available()) return false;
            if (pipe_m) return pipe_m->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_m_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpm::NvapiD3D11CubinPipeline>();
                if (p->init(dev, g_model_m, rw, rh, out_w, out_h, cdata, csize)) {
                    pipe_m = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D11 Preset M pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D11", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D11 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        } else {
            if (!bpk::NvapiD3D11CubinApi::get().available()) return false;
            if (pipe_k) return pipe_k->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_k_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            const bool fast_k = (mode == EngineMode::PresetK_Fast);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpk::NvapiD3D11KPipeline>();
                if (p->init(dev, g_model_k, rw, rh, out_w, out_h, cdata, csize,
                            /*use_fp8=*/true, /*use_fast_l_tex=*/false, /*apply_fp8_heuristics=*/!g_model_k_is_qat,
                            /*fast_mode=*/fast_k)) {
                    pipe_k = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: D3D11 Preset K FP8 pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            update_runtime_status("D3D11", engine_mode_name(mode, active_arch), gpu_name, rw, rh, out_w, out_h);
            log_msg("Initialized D3D11 Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        }
    }

    void destroy() {
        if (pipe_m) { pipe_m->destroy(); pipe_m.reset(); }
        if (pipe_k) { pipe_k->destroy(); pipe_k.reset(); }
        if (pipe_l) { pipe_l->destroy(); pipe_l.reset(); }
        init_attempted = false;
    }
};

std::mutex g_d12_mtx;
std::unordered_map<const NVSDK_NGX_Handle*, std::unique_ptr<DlssD3D12Instance>> g_d12_instances;

std::mutex g_d11_mtx;
std::unordered_map<const NVSDK_NGX_Handle*, std::unique_ptr<DlssD3D11Instance>> g_d11_instances;

struct DlssVulkanInstance {
    NVSDK_NGX_Handle* handle = nullptr;
    bool owns_synthetic_handle = false;
    bool uses_direct_snippet = false;
    VkDeviceContext vk_ctx{};
    int max_rw = 0, max_rh = 0, ow = 0, oh = 0;
    int create_flags = 0;
    bool preset_intercept = false;
    unsigned int requested_preset = 0;
    EngineMode mode = EngineMode::PresetM_Exact;
    GpuArch active_arch = GpuArch::Unknown;

    bool is_hdr = true;
    bool mv_low_res = true;
    bool mv_jittered = false;
    bool depth_inverted = true;
    bool auto_exposure = false;

    std::unique_ptr<bpm::VkCubinPipeline> pipe_m;
    std::unique_ptr<bpk::VkKPipeline>     pipe_k;
    bool init_attempted = false;
    int frame_idx = 0;
    bool last_was_blackwell = false;

    bool init_runtime(int rw, int rh, int out_w, int out_h) {
        if (!vk_ctx.inst || !vk_ctx.pd || !vk_ctx.dev) {
            if (!lookup_vk_device_context(vk_ctx.dev, vk_ctx)) return false;
        }
        if (engine_is_preset_m(mode)) {
            if (pipe_m) return pipe_m->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_m_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpm::VkCubinPipeline>();
                if (p->init(vk_ctx.inst, vk_ctx.pd, vk_ctx.dev, vk_ctx.gipa, vk_ctx.gdpa,
                            g_model_m, rw, rh, out_w, out_h, cdata, csize)) {
                    pipe_m = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: Vulkan Preset M pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            log_msg("Initialized Vulkan Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        } else {
            if (pipe_k) return pipe_k->ensure_resolution(rw, rh, out_w, out_h);
            if (init_attempted) return false;
            init_attempted = true;
            if (!ensure_model_k_loaded()) return false;
            std::string gpu_name;
            const GpuArch detected_arch = detect_gpu_arch_nvapi(gpu_name);
            CubinCandidate cands[2]{};
            const int ncands = get_cubin_candidates(mode, detected_arch, cands);
            const bool fast_k = (mode == EngineMode::PresetK_Fast);
            const int sm_cnt = bpk::NvapiCubinApi::get().sm_count;
            bool ok = false;
            for (int i = 0; i < ncands; ++i) {
                const uint8_t* cdata = nullptr;
                uint32_t csize = 0;
                if (!load_rcdata(cands[i].res_id, cdata, csize)) continue;
                auto p = std::make_unique<bpk::VkKPipeline>();
                if (p->init(vk_ctx.inst, vk_ctx.pd, vk_ctx.dev, vk_ctx.gipa, vk_ctx.gdpa,
                            g_model_k, rw, rh, out_w, out_h, cdata, csize, sm_cnt,
                            /*use_fp8=*/true, /*use_fast_l_tex=*/false, /*apply_fp8_heuristics=*/!g_model_k_is_qat,
                            /*use_l_quad_tex=*/false, /*fast_mode=*/fast_k)) {
                    pipe_k = std::move(p);
                    active_arch = cands[i].arch;
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                log_msg("WARNING: Vulkan Preset K FP8 pipeline init(%dx%d -> %dx%d) failed on '%s' (%s)!",
                        rw, rh, out_w, out_h, gpu_name.empty() ? "unknown GPU" : gpu_name.c_str(), gpu_arch_name(detected_arch));
                return false;
            }
            frame_idx = 0;
            log_msg("Initialized Vulkan Odd DLSS [%s] on '%s' (%s): %dx%d -> %dx%d (HDR=%d MVLow=%d MVJit=%d DepthInv=%d AutoExp=%d)",
                    engine_mode_name(mode, active_arch),
                    gpu_name.empty() ? "NVIDIA GPU" : gpu_name.c_str(),
                    gpu_arch_name(active_arch),
                    rw, rh, out_w, out_h,
                    int(is_hdr), int(mv_low_res), int(mv_jittered), int(depth_inverted), int(auto_exposure));
            return true;
        }
    }

    void destroy() {
        if (pipe_m) { pipe_m->destroy(); pipe_m.reset(); }
        if (pipe_k) { pipe_k->destroy(); pipe_k.reset(); }
        init_attempted = false;
    }
};

std::mutex g_vk_mtx;
std::unordered_map<const NVSDK_NGX_Handle*, std::unique_ptr<DlssVulkanInstance>> g_vk_instances;

static bool has_streamline_interposer() {
    static std::atomic<int> s_state{-1}; // -1=unchecked, 0=no, 1=yes
    int v = s_state.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    bool loaded = (GetModuleHandleW(L"sl.interposer.dll") != nullptr);
    s_state.store(loaded ? 1 : 0, std::memory_order_relaxed);
    return loaded;
}

template <typename T>
static T* unwrap_streamline_com(T* obj, bool& unwrapped) {
    unwrapped = false;
    if (!obj || !has_streamline_interposer()) return obj;
    static const GUID kStreamlineUnwrapGuid = {
        0xADEC44E2u, 0x61F0u, 0x45C3u, { 0xAD, 0x9F, 0x1B, 0x37, 0x37, 0x92, 0x84, 0xFF }
    };
    void* native_ptr = nullptr;
    if (SUCCEEDED(obj->QueryInterface(kStreamlineUnwrapGuid, &native_ptr)) && native_ptr) {
        T* native_t = reinterpret_cast<T*>(native_ptr);
        native_t->Release();
        if (native_t != obj) {
            unwrapped = true;
            return native_t;
        }
    }
    return obj;
}

bool eval_blackwell_d3d12(DlssD3D12Instance& inst, ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Parameter* params) {
    g_last_breadcrumb.store("eval_d12_enter");
    if (!cmd || !params) return false;
    bool cmd_unwrapped = false;
    ID3D12GraphicsCommandList* native_cmd = unwrap_streamline_com(cmd, cmd_unwrapped);
    D3D12_COMMAND_LIST_TYPE cmd_type = native_cmd->GetType();
    if (cmd_type != D3D12_COMMAND_LIST_TYPE_DIRECT && cmd_type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return false;

    bool res_u = false;
    ID3D12Resource* r_col = unwrap_streamline_com(get_param_res(params, NVSDK_NGX_Parameter_Color), res_u);
    ID3D12Resource* r_dep = unwrap_streamline_com(get_param_res(params, NVSDK_NGX_Parameter_Depth), res_u);
    ID3D12Resource* r_mv  = unwrap_streamline_com(get_param_res(params, NVSDK_NGX_Parameter_MotionVectors), res_u);
    ID3D12Resource* r_out = unwrap_streamline_com(get_param_res(params, NVSDK_NGX_Parameter_Output), res_u);
    ID3D12Resource* r_exp = unwrap_streamline_com(get_param_res(params, NVSDK_NGX_Parameter_ExposureTexture), res_u);
    if (!r_col || !r_dep || !r_mv || !r_out) return false;

    ComPtr<ID3D12Device> dev_ref;
    ID3D12Device* dev = nullptr;
    if (SUCCEEDED(native_cmd->GetDevice(IID_PPV_ARGS(&dev_ref))) && dev_ref) dev = dev_ref.Get();
    if (!dev) dev = inst.dev ? inst.dev : g_d3d12_device;
    if (!dev) return false;
    bool dev_unwrapped = false;
    dev = unwrap_streamline_com(dev, dev_unwrapped);

    D3D12_RESOURCE_DESC dc = r_col->GetDesc();
    D3D12_RESOURCE_DESC dd = r_dep->GetDesc();
    D3D12_RESOURCE_DESC dm = r_mv->GetDesc();
    D3D12_RESOURCE_DESC dout = r_out->GetDesc();

    UINT col_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, 0);
    UINT col_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, 0);
    UINT dep_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 0);
    UINT dep_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 0);
    UINT mv_bx  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, 0);
    UINT mv_by  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, 0);
    UINT out_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 0);
    UINT out_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 0);

    int rw = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 0));
    int rh = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 0));
    if (rw <= 0) rw = inst.max_rw > 0 ? inst.max_rw : int(dc.Width);
    if (rh <= 0) rh = inst.max_rh > 0 ? inst.max_rh : int(dc.Height);
    rw = std::min(rw, int(dc.Width) - int(col_bx));
    rh = std::min(rh, int(dc.Height) - int(col_by));
    rw = std::min(rw, int(dd.Width) - int(dep_bx));
    rh = std::min(rh, int(dd.Height) - int(dep_by));

    int ow = inst.ow > 0 ? inst.ow : int(dout.Width);
    int oh = inst.oh > 0 ? inst.oh : int(dout.Height);
    ow = std::min(ow, int(dout.Width) - int(out_bx));
    oh = std::min(oh, int(dout.Height) - int(out_by));

    int mv_w = inst.mv_low_res ? rw : ow;
    int mv_h = inst.mv_low_res ? rh : oh;
    mv_w = std::min(mv_w, int(dm.Width) - int(mv_bx));
    mv_h = std::min(mv_h, int(dm.Height) - int(mv_by));
    if (rw < 32 || rh < 32 || ow < 32 || oh < 32 || mv_w < 16 || mv_h < 16) return false;

    float jx = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_X, 0.0f);
    float jy = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_Y, 0.0f);
    float mv_sx = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_X, 1.0f);
    float mv_sy = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_Y, 1.0f);
    if (mv_sx == 0.0f) mv_sx = 1.0f;
    if (mv_sy == 0.0f) mv_sy = 1.0f;

    float pre_exp = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1.0f);
    if (!std::isfinite(pre_exp) || pre_exp <= 1e-6f) pre_exp = 1.0f;
    float exp_scale = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.0f);
    if (!std::isfinite(exp_scale) || exp_scale <= 1e-6f) exp_scale = 1.0f;

    bool reset = (get_param_i(params, NVSDK_NGX_Parameter_Reset, 0) != 0) ||
                 (inst.frame_idx == 0) || !inst.last_was_blackwell;

    if (!inst.init_runtime(dev, rw, rh, ow, oh)) return false;

    if (inst.frame_idx == 0) {
        log_msg("EvalFrame0(D3D12 %s): %dx%d -> %dx%d tex(c=%llux%u d=%llux%u m=%llux%u o=%llux%u) fmt(col=%d dep=%d mv=%d out=%d) sub(c=%u,%u d=%u,%u m=%u,%u o=%u,%u) preExp=%.3f mvS=(%.2f,%.2f) extExp=%d cmdType=%d unwrap(c=%d,d=%d)",
                engine_mode_name(inst.mode, inst.active_arch), rw, rh, ow, oh,
                (unsigned long long)dc.Width, dc.Height, (unsigned long long)dd.Width, dd.Height,
                (unsigned long long)dm.Width, dm.Height, (unsigned long long)dout.Width, dout.Height,
                int(dc.Format), int(dd.Format), int(dm.Format), int(dout.Format),
                col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
                pre_exp, mv_sx, mv_sy, int(r_exp != nullptr), int(cmd_type), int(cmd_unwrapped), int(dev_unwrapped));
    }

    bool ok = false;
    int launch_err = 0;
    const char* launch_stg = "ok";
    if (inst.pipe_m) {
        ok = inst.pipe_m->evaluate(
            native_cmd, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
        launch_err = inst.pipe_m->last_launch_status();
        launch_stg = inst.pipe_m->last_launch_stage();
    } else if (inst.pipe_k) {
        ok = inst.pipe_k->evaluate(
            native_cmd, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
        launch_err = inst.pipe_k->last_launch_status();
        launch_stg = inst.pipe_k->last_launch_stage();
    } else if (inst.pipe_l) {
        ok = inst.pipe_l->evaluate(
            native_cmd, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    }
    if (!ok) {
        static std::atomic<int> s_err_logs{0};
        if (s_err_logs.fetch_add(1) < 8) {
            log_msg("WARNING: D3D12 %s evaluate() FAILED (nvapi_launch=%d stage=%s cmd=%p native=%p) -> falling back to Stock DLSS!",
                    engine_mode_name(inst.mode, inst.active_arch), launch_err, launch_stg, cmd, native_cmd);
        }
    }
    if (ok) {
        inst.frame_idx++;
        inst.last_was_blackwell = true;
    }
    return ok;
}

bool eval_blackwell_d3d11(DlssD3D11Instance& inst, ID3D11DeviceContext* ctx, const NVSDK_NGX_Parameter* params) {
    if (!ctx || !params) return false;
    ID3D11Resource* r_col = get_param_res_d3d11(params, NVSDK_NGX_Parameter_Color);
    ID3D11Resource* r_dep = get_param_res_d3d11(params, NVSDK_NGX_Parameter_Depth);
    ID3D11Resource* r_mv  = get_param_res_d3d11(params, NVSDK_NGX_Parameter_MotionVectors);
    ID3D11Resource* r_out = get_param_res_d3d11(params, NVSDK_NGX_Parameter_Output);
    ID3D11Resource* r_exp = get_param_res_d3d11(params, NVSDK_NGX_Parameter_ExposureTexture);
    if (!r_col || !r_dep || !r_mv || !r_out) return false;

    ComPtr<ID3D11Device> dev_ref;
    ctx->GetDevice(&dev_ref);
    ID3D11Device* dev = dev_ref ? dev_ref.Get() : (inst.dev ? inst.dev : g_d3d11_device);
    if (!dev) return false;

    ComPtr<ID3D11Texture2D> tc, td, tm, tout;
    if (FAILED(r_col->QueryInterface(IID_PPV_ARGS(&tc))) ||
        FAILED(r_dep->QueryInterface(IID_PPV_ARGS(&td))) ||
        FAILED(r_mv->QueryInterface(IID_PPV_ARGS(&tm))) ||
        FAILED(r_out->QueryInterface(IID_PPV_ARGS(&tout)))) return false;
    D3D11_TEXTURE2D_DESC dc{}, dd{}, dm{}, dout{};
    tc->GetDesc(&dc); td->GetDesc(&dd); tm->GetDesc(&dm); tout->GetDesc(&dout);

    UINT col_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, 0);
    UINT col_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, 0);
    UINT dep_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 0);
    UINT dep_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 0);
    UINT mv_bx  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, 0);
    UINT mv_by  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, 0);
    UINT out_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 0);
    UINT out_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 0);

    int rw = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 0));
    int rh = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 0));
    if (rw <= 0) rw = inst.max_rw > 0 ? inst.max_rw : int(dc.Width);
    if (rh <= 0) rh = inst.max_rh > 0 ? inst.max_rh : int(dc.Height);
    rw = std::min(rw, int(dc.Width) - int(col_bx));
    rh = std::min(rh, int(dc.Height) - int(col_by));
    rw = std::min(rw, int(dd.Width) - int(dep_bx));
    rh = std::min(rh, int(dd.Height) - int(dep_by));

    int ow = inst.ow > 0 ? inst.ow : int(dout.Width);
    int oh = inst.oh > 0 ? inst.oh : int(dout.Height);
    ow = std::min(ow, int(dout.Width) - int(out_bx));
    oh = std::min(oh, int(dout.Height) - int(out_by));

    int mv_w = inst.mv_low_res ? rw : ow;
    int mv_h = inst.mv_low_res ? rh : oh;
    mv_w = std::min(mv_w, int(dm.Width) - int(mv_bx));
    mv_h = std::min(mv_h, int(dm.Height) - int(mv_by));
    if (rw < 32 || rh < 32 || ow < 32 || oh < 32 || mv_w < 16 || mv_h < 16) return false;

    float jx = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_X, 0.0f);
    float jy = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_Y, 0.0f);
    float mv_sx = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_X, 1.0f);
    float mv_sy = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_Y, 1.0f);
    if (mv_sx == 0.0f) mv_sx = 1.0f;
    if (mv_sy == 0.0f) mv_sy = 1.0f;

    float pre_exp = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1.0f);
    if (!std::isfinite(pre_exp) || pre_exp <= 1e-6f) pre_exp = 1.0f;
    float exp_scale = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.0f);
    if (!std::isfinite(exp_scale) || exp_scale <= 1e-6f) exp_scale = 1.0f;

    bool reset = (get_param_i(params, NVSDK_NGX_Parameter_Reset, 0) != 0) ||
                 (inst.frame_idx == 0) || !inst.last_was_blackwell;

    if (!inst.init_runtime(dev, rw, rh, ow, oh)) return false;

    if (inst.frame_idx == 0) {
        log_msg("EvalFrame0(D3D11 %s): %dx%d -> %dx%d fmt(col=%d dep=%d mv=%d out=%d) sub(c=%u,%u d=%u,%u m=%u,%u o=%u,%u) preExp=%.3f mvS=(%.2f,%.2f) extExp=%d",
                engine_mode_name(inst.mode, inst.active_arch), rw, rh, ow, oh,
                int(dc.Format), int(dd.Format), int(dm.Format), int(dout.Format),
                col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
                pre_exp, mv_sx, mv_sy, int(r_exp != nullptr));
    }

    bool ok = false;
    if (inst.pipe_m) {
        ok = inst.pipe_m->evaluate(
            ctx, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    } else if (inst.pipe_k) {
        ok = inst.pipe_k->evaluate(
            ctx, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    } else if (inst.pipe_l) {
        ok = inst.pipe_l->evaluate(
            ctx, r_col, r_dep, r_mv, r_out, r_exp,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    }
    if (ok) {
        if (inst.frame_idx == 0) {
            bool used_imm = inst.pipe_m ? inst.pipe_m->used_imm_ctx() : (inst.pipe_k ? inst.pipe_k->used_imm_ctx() : false);
            bool fb_out   = inst.pipe_m ? inst.pipe_m->used_fallback_out() : (inst.pipe_k ? inst.pipe_k->used_fallback_out() : false);
            uint32_t hcol = inst.pipe_m ? inst.pipe_m->last_h_col() : (inst.pipe_k ? inst.pipe_k->last_h_col() : 0u);
            uint32_t sout = inst.pipe_m ? inst.pipe_m->last_s_out() : (inst.pipe_k ? inst.pipe_k->last_s_out() : 0u);
            log_msg("EvalFrame0(D3D11 OK): ctxType=%d usedImm=%d fbOut=%d outBind=0x%X misc(c=0x%X d=0x%X m=0x%X o=0x%X) mips(c=%u o=%u) hCol=0x%X sOut=0x%X",
                    int(ctx->GetType()), int(used_imm), int(fb_out), unsigned(dout.BindFlags),
                    unsigned(dc.MiscFlags), unsigned(dd.MiscFlags), unsigned(dm.MiscFlags), unsigned(dout.MiscFlags),
                    unsigned(dc.MipLevels), unsigned(dout.MipLevels), hcol, sout);
        }
        inst.frame_idx++;
        inst.last_was_blackwell = true;
    } else {
        int32_t st = inst.pipe_m ? inst.pipe_m->last_launch_status() : (inst.pipe_k ? inst.pipe_k->last_launch_status() : 0);
        log_msg("WARNING: D3D11 evaluate failed (ctxType=%d nvapiStatus=%d outBind=0x%X sameColOut=%d) -> falling back to Stock DLSS",
                int(ctx->GetType()), int(st), unsigned(dout.BindFlags), int(r_col == r_out));
    }
    return ok;
}

bool eval_blackwell_vulkan(DlssVulkanInstance& inst, VkCommandBuffer cmd, const NVSDK_NGX_Parameter* params) {
    g_last_breadcrumb.store("eval_vk_enter");
    if (!cmd || !params) return false;

    const NVSDK_NGX_Resource_VK* r_col = get_param_res_vk(params, NVSDK_NGX_Parameter_Color);
    const NVSDK_NGX_Resource_VK* r_dep = get_param_res_vk(params, NVSDK_NGX_Parameter_Depth);
    const NVSDK_NGX_Resource_VK* r_mv  = get_param_res_vk(params, NVSDK_NGX_Parameter_MotionVectors);
    const NVSDK_NGX_Resource_VK* r_out = get_param_res_vk(params, NVSDK_NGX_Parameter_Output);
    const NVSDK_NGX_Resource_VK* r_exp = get_param_res_vk(params, NVSDK_NGX_Parameter_ExposureTexture);
    if (!r_col || !r_dep || !r_mv || !r_out) return false;
    if (r_col->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW ||
        r_dep->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW ||
        r_mv->Type  != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW ||
        r_out->Type != NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW) {
        return false;
    }

    const auto& ci = r_col->Resource.ImageViewInfo;
    const auto& di = r_dep->Resource.ImageViewInfo;
    const auto& mi = r_mv->Resource.ImageViewInfo;
    const auto& oi = r_out->Resource.ImageViewInfo;
    const NVSDK_NGX_ImageViewInfo_VK* ei = (r_exp && r_exp->Type == NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW)
        ? &r_exp->Resource.ImageViewInfo : nullptr;
    if (!ci.ImageView || !di.ImageView || !mi.ImageView || !oi.ImageView) return false;

    uint32_t col_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_X, 0);
    uint32_t col_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Color_Subrect_Base_Y, 0);
    uint32_t dep_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X, 0);
    uint32_t dep_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y, 0);
    uint32_t mv_bx  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X, 0);
    uint32_t mv_by  = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, 0);
    uint32_t out_bx = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_X, 0);
    uint32_t out_by = get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Output_Subrect_Base_Y, 0);

    int rw = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, 0));
    int rh = int(get_param_ui(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, 0));
    if (rw <= 0) rw = inst.max_rw > 0 ? inst.max_rw : int(ci.Width);
    if (rh <= 0) rh = inst.max_rh > 0 ? inst.max_rh : int(ci.Height);
    rw = std::min(rw, int(ci.Width) - int(col_bx));
    rh = std::min(rh, int(ci.Height) - int(col_by));
    rw = std::min(rw, int(di.Width) - int(dep_bx));
    rh = std::min(rh, int(di.Height) - int(dep_by));

    int ow = inst.ow > 0 ? inst.ow : int(oi.Width);
    int oh = inst.oh > 0 ? inst.oh : int(oi.Height);
    ow = std::min(ow, int(oi.Width) - int(out_bx));
    oh = std::min(oh, int(oi.Height) - int(out_by));

    int mv_w = inst.mv_low_res ? rw : ow;
    int mv_h = inst.mv_low_res ? rh : oh;
    mv_w = std::min(mv_w, int(mi.Width) - int(mv_bx));
    mv_h = std::min(mv_h, int(mi.Height) - int(mv_by));
    if (rw < 32 || rh < 32 || ow < 32 || oh < 32 || mv_w < 16 || mv_h < 16) return false;

    float jx = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_X, 0.0f);
    float jy = get_param_f(params, NVSDK_NGX_Parameter_Jitter_Offset_Y, 0.0f);
    float mv_sx = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_X, 1.0f);
    float mv_sy = get_param_f(params, NVSDK_NGX_Parameter_MV_Scale_Y, 1.0f);
    if (mv_sx == 0.0f) mv_sx = 1.0f;
    if (mv_sy == 0.0f) mv_sy = 1.0f;

    float pre_exp = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1.0f);
    if (!std::isfinite(pre_exp) || pre_exp <= 1e-6f) pre_exp = 1.0f;
    float exp_scale = get_param_f(params, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.0f);
    if (!std::isfinite(exp_scale) || exp_scale <= 1e-6f) exp_scale = 1.0f;

    bool reset = (get_param_i(params, NVSDK_NGX_Parameter_Reset, 0) != 0) ||
                 (inst.frame_idx == 0) || !inst.last_was_blackwell;

    if (!inst.init_runtime(rw, rh, ow, oh)) return false;

    if (inst.frame_idx == 0) {
        log_msg("EvalFrame0(Vulkan %s): %dx%d -> %dx%d tex(c=%ux%u d=%ux%u m=%ux%u o=%ux%u) fmt(col=%d dep=%d mv=%d out=%d) sub(c=%u,%u d=%u,%u m=%u,%u o=%u,%u) preExp=%.3f mvS=(%.2f,%.2f) extExp=%d",
                engine_mode_name(inst.mode, inst.active_arch), rw, rh, ow, oh,
                ci.Width, ci.Height, di.Width, di.Height, mi.Width, mi.Height, oi.Width, oi.Height,
                int(ci.Format), int(di.Format), int(mi.Format), int(oi.Format),
                col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
                pre_exp, mv_sx, mv_sy, int(ei != nullptr));
    }

    bool ok = false;
    if (inst.pipe_m) {
        ok = inst.pipe_m->evaluate(
            cmd, ci, di, mi, oi, ei,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    } else if (inst.pipe_k) {
        ok = inst.pipe_k->evaluate(
            cmd, ci, di, mi, oi, ei,
            col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by,
            rw, rh, ow, oh, mv_w, mv_h,
            jx, jy, mv_sx, mv_sy, pre_exp, exp_scale,
            inst.is_hdr, inst.mv_low_res, inst.mv_jittered, inst.depth_inverted, inst.auto_exposure, reset);
    }
    if (!ok) {
        static std::atomic<int> s_vk_err_logs{0};
        if (s_vk_err_logs.fetch_add(1) < 8) {
            log_msg("WARNING: Vulkan %s evaluate() FAILED (outFmt=%d) -> falling back to Stock DLSS!",
                    engine_mode_name(inst.mode, inst.active_arch), int(oi.Format));
        }
    }
    if (ok) {
        inst.frame_idx++;
        inst.last_was_blackwell = true;
    }
    return ok;
}

static std::atomic<unsigned int> g_synth_handle_id{0x506B0001u};

static NVSDK_NGX_Result NVSDK_CONV bw_fallback_optimal_settings(NVSDK_NGX_Parameter* p) {
    if (!p) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    unsigned int w = get_param_ui(p, NVSDK_NGX_Parameter_Width, 0u);
    if (w == 0u) w = get_param_ui(p, NVSDK_NGX_EParameter_Width, 1920u);
    unsigned int h = get_param_ui(p, NVSDK_NGX_Parameter_Height, 0u);
    if (h == 0u) h = get_param_ui(p, NVSDK_NGX_EParameter_Height, 1080u);
    int pq = get_param_i(p, NVSDK_NGX_Parameter_PerfQualityValue, -1);
    if (pq < 0) pq = get_param_i(p, NVSDK_NGX_EParameter_PerfQualityValue, int(NVSDK_NGX_PerfQuality_Value_MaxQuality));

    auto rnd = [](double v) -> unsigned int { return (unsigned int)(v + 0.5); };
    unsigned int rw = 0, rh = 0, min_w = 0, min_h = 0, max_w = 0, max_h = 0;
    switch (pq) {
        case NVSDK_NGX_PerfQuality_Value_MaxPerf: // 0.50x
            rw = rnd(double(w) * 0.5); rh = rnd(double(h) * 0.5);
            min_w = rw; min_h = rh; max_w = w; max_h = h;
            break;
        case NVSDK_NGX_PerfQuality_Value_Balanced: // 0.58x
            rw = rnd(double(w) * 0.58); rh = rnd(double(h) * 0.58);
            min_w = rnd(double(w) * 0.5); min_h = rnd(double(h) * 0.5); max_w = w; max_h = h;
            break;
        case NVSDK_NGX_PerfQuality_Value_MaxQuality: // 0.6667x
            rw = rnd(double(w) / 1.5); rh = rnd(double(h) / 1.5);
            min_w = rnd(double(w) * 0.5); min_h = rnd(double(h) * 0.5); max_w = w; max_h = h;
            break;
        case NVSDK_NGX_PerfQuality_Value_UltraPerformance: // 0.3333x
            rw = rnd(double(w) / 3.0); rh = rnd(double(h) / 3.0);
            min_w = rw; min_h = rh; max_w = rw; max_h = rh;
            break;
        case NVSDK_NGX_PerfQuality_Value_UltraQuality: // unsupported in DLSS 310.9.1.0 -> 0x0
            rw = 0; rh = 0; min_w = 0; min_h = 0; max_w = 0; max_h = 0;
            break;
        case NVSDK_NGX_PerfQuality_Value_DLAA: // 1.0x
            rw = w; rh = h;
            min_w = rnd(double(w) * 0.99); min_h = rnd(double(h) * 0.99); max_w = w; max_h = h;
            break;
        default:
            rw = rnd(double(w) / 1.5); rh = rnd(double(h) / 1.5);
            min_w = rnd(double(w) * 0.5); min_h = rnd(double(h) * 0.5); max_w = w; max_h = h;
            break;
    }
    p->Set(NVSDK_NGX_Parameter_OutWidth, rw);
    p->Set(NVSDK_NGX_Parameter_OutHeight, rh);
    p->Set(NVSDK_NGX_EParameter_OutWidth, rw);
    p->Set(NVSDK_NGX_EParameter_OutHeight, rh);
    p->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, max_w);
    p->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, max_h);
    p->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, min_w);
    p->Set(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, min_h);
    p->Set(NVSDK_NGX_Parameter_Sharpness, 0.35f);
    p->Set(NVSDK_NGX_EParameter_Sharpness, 0.35f);
    return NVSDK_NGX_Result_Success;
}

static NVSDK_NGX_Result NVSDK_CONV bw_fallback_get_stats(NVSDK_NGX_Parameter* p) {
    if (!p) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    p->Set(NVSDK_NGX_Parameter_SizeInBytes, (unsigned long long)(128ull * 1024ull * 1024ull));
    p->Set(NVSDK_NGX_EParameter_OptLevel, 40u);
    p->Set(NVSDK_NGX_EParameter_IsDevSnippetBranch, 0u);
    return NVSDK_NGX_Result_Success;
}

static void patch_capability_params(NVSDK_NGX_Parameter* p, bool is_d3d12 = true) {
    if (!p) return;
    int avail = 0;
    p->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    if (!avail && is_d3d12 && g_d3d12_device && g_direct_dlss.ensure_ready(g_d3d12_device, p) && g_direct_dlss.PopulateParameters) {
        g_direct_dlss.PopulateParameters(p);
        p->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    } else if (!avail && !is_d3d12 && g_d3d11_device && g_direct_dlss.ensure_ready_d3d11(g_d3d11_device, p) && g_direct_dlss.D11_PopulateParameters) {
        g_direct_dlss.D11_PopulateParameters(p);
        p->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    }
    if (!avail) {
        p->Set(NVSDK_NGX_Parameter_SuperSampling_Available, 1);
        p->Set(NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, 0);
        p->Set(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, int(NVSDK_NGX_Result_Success));
    }
    if (is_d3d12) {
        int fg_avail = 0;
        p->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &fg_avail);
        if (!fg_avail && g_d3d12_device && g_direct_dlssg.ensure_ready(g_d3d12_device, p) && g_direct_dlssg.PopulateParameters) {
            g_direct_dlssg.PopulateParameters(p);
        }
        int dlssd_avail = 0;
        p->Get("SuperSamplingDenoising.Available", &dlssd_avail);
        if (!dlssd_avail && g_d3d12_device && g_direct_dlssd.ensure_ready(g_d3d12_device, p) && g_direct_dlssd.PopulateParameters) {
            g_direct_dlssd.PopulateParameters(p);
        }
    }
    void* cb = nullptr;
    p->Get(NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, &cb);
    if (!cb) p->Set(NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, reinterpret_cast<void*>(&bw_fallback_optimal_settings));
    cb = nullptr;
    p->Get(NVSDK_NGX_Parameter_DLSSGetStatsCallback, &cb);
    if (!cb) p->Set(NVSDK_NGX_Parameter_DLSSGetStatsCallback, reinterpret_cast<void*>(&bw_fallback_get_stats));
}

static void patch_capability_params_vk(NVSDK_NGX_Parameter* p, VkDevice dev = VK_NULL_HANDLE) {
    if (!p) return;
    int avail = 0;
    p->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
    if (!avail) {
        VkDeviceContext ctx{};
        if (lookup_vk_device_context(dev, ctx) && g_direct_dlss.ensure_ready_vulkan(ctx, p) && g_direct_dlss.VK_PopulateParameters) {
            g_direct_dlss.VK_PopulateParameters(p);
            p->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &avail);
        }
    }
    if (!avail) {
        p->Set(NVSDK_NGX_Parameter_SuperSampling_Available, 1);
        p->Set(NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, 0);
        p->Set(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, int(NVSDK_NGX_Result_Success));
    }
    void* cb = nullptr;
    p->Get(NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, &cb);
    if (!cb) p->Set(NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, reinterpret_cast<void*>(&bw_fallback_optimal_settings));
    cb = nullptr;
    p->Get(NVSDK_NGX_Parameter_DLSSGetStatsCallback, &cb);
    if (!cb) p->Set(NVSDK_NGX_Parameter_DLSSGetStatsCallback, reinterpret_cast<void*>(&bw_fallback_get_stats));
}

} // anonymous namespace

// =============================================================================
// 6. Export Resolver & Intercepted D3D12 / D3D11 NGX Exports
// =============================================================================
extern "C" {

void* bpk_resolve_real_export(int idx) {
    if (idx < 0 || idx >= kNumExports) return nullptr;
    ensure_real_nvngx();
    return g_real_export_ptrs[idx];
}

// D3D12 signatures
using PFN_D3D12_Init = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version);
using PFN_D3D12_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_D3D12_Init_ProjectID = NVSDK_NGX_Result (NVSDK_CONV*)(
    const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_D3D12_CreateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_D3D12_EvaluateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
using PFN_D3D12_ReleaseFeature = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
using PFN_D3D12_Shutdown = NVSDK_NGX_Result (NVSDK_CONV*)(void);
using PFN_D3D12_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D12Device*, unsigned int*);
using PFN_D3D12_GetCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter**);
using PFN_D3D12_GetDevCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D12Device*, NVSDK_NGX_Parameter**);
using PFN_D3D12_GetFeatReqs = NVSDK_NGX_Result (NVSDK_CONV*)(
    IDXGIAdapter*, const NVSDK_NGX_FeatureDiscoveryInfo*, NVSDK_NGX_FeatureRequirement*);

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetFeatureRequirements(
    IDXGIAdapter* Adapter, const NVSDK_NGX_FeatureDiscoveryInfo* Discovery, NVSDK_NGX_FeatureRequirement* OutSupported)
{
    if (Discovery && Discovery->ApplicationDataPath) {
        record_init_context(Discovery->Identifier.v.ApplicationId, Discovery->ApplicationDataPath, Discovery->FeatureInfo);
    }
    auto fn = reinterpret_cast<PFN_D3D12_GetFeatReqs>(bpk_resolve_real_export(38));
    NVSDK_NGX_Result r = fn ? fn(Adapter, Discovery, OutSupported) : NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    if (OutSupported && Discovery && (NVSDK_NGX_FAILED(r) || OutSupported->FeatureSupported != NVSDK_NGX_FeatureSupportResult_Supported)) {
        if (Discovery->FeatureID == NVSDK_NGX_Feature_SuperSampling ||
            Discovery->FeatureID == NVSDK_NGX_Feature_FrameGeneration ||
            int(Discovery->FeatureID) == 13)
        {
            OutSupported->FeatureSupported = NVSDK_NGX_FeatureSupportResult_Supported;
            if (OutSupported->MinHWArchitecture == 0) OutSupported->MinHWArchitecture = 0x160u;
            if (OutSupported->MinOSVersion[0] == '\0') std::strcpy(OutSupported->MinOSVersion, "10.0.19041");
            r = NVSDK_NGX_Result_Success;
        }
    }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetCapabilityParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D12_GetCapParams>(bpk_resolve_real_export(36));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, true);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetDeviceCapabilityParameters(ID3D12Device* InDevice, NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D12_GetDevCapParams>(bpk_resolve_real_export(37));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InDevice, OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, true);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D12_GetCapParams>(bpk_resolve_real_export(39));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, true);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    ID3D12Device* InDevice, NVSDK_NGX_Version InSDKVersion)
{
    record_init_context(InApplicationId, InApplicationDataPath, nullptr);
    auto fn = reinterpret_cast<PFN_D3D12_Init>(bpk_resolve_real_export(41));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion);
    log_msg("NVSDK_NGX_D3D12_Init(app=%llu, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d12_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init_Ext(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    ID3D12Device* InDevice, NVSDK_NGX_Version InSDKVersion,
    const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(InApplicationId, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_D3D12_Init_Ext>(bpk_resolve_real_export(42));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_D3D12_Init_Ext(app=%llu, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d12_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init_ProjectID(
    const char* InProjectId, NVSDK_NGX_EngineType InEngineType, const char* InEngineVersion,
    const wchar_t* InApplicationDataPath, ID3D12Device* InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(0ull, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_D3D12_Init_ProjectID>(bpk_resolve_real_export(43));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InProjectId, InEngineType, InEngineVersion, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_D3D12_Init_ProjectID(proj=%s, dev=%p, ver=0x%X) -> 0x%08X",
            InProjectId ? InProjectId : "(null)", InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d12_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_CreateFeature(
    ID3D12GraphicsCommandList* InCmdList, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle)
{
    PresetDecision pd{};
    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && InParameters) {
        pd = evaluate_preset_decision(InParameters);
        log_preset_hints("D3D12", InParameters, pd);
    }

    NVSDK_NGX_Result r = NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    bool synth_handle = false;
    bool direct_snippet = false;
    // When intercepting with Odd DLSS on a supported GPU (SM 8.9 / SM 12.0), avoid calling Stock DLSS
    // CreateFeature so NVIDIA's unused ~200-350 MB temporal/weight VRAM isn't allocated alongside ours!
    bool skip_stock_create = false;
    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept && OutHandle) {
        std::string gpu_nm;
        GpuArch arch = detect_gpu_arch_nvapi(gpu_nm);
        if (arch == GpuArch::SM120 || arch == GpuArch::SM89) {
            bool weights_ok = engine_is_preset_l(pd.mode) ? ensure_model_l_loaded()
                            : engine_is_preset_m(pd.mode) ? ensure_model_m_loaded()
                            : ensure_model_k_loaded();
            if (weights_ok) skip_stock_create = true;
        }
    }
    auto fn = reinterpret_cast<PFN_D3D12_CreateFeature>(bpk_resolve_real_export(33));
    if (skip_stock_create) {
        struct BwSynthHandle { unsigned int id; };
        auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
        *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
        synth_handle = true;
        r = NVSDK_NGX_Result_Success;
    } else {
        ScopedPresetSanitizer sanitizer(InParameters, InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept);
        if (fn) r = fn(InCmdList, InFeatureID, InParameters, OutHandle);

        if (NVSDK_NGX_FAILED(r)) {
            if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle) {
                ID3D12Device* dev_for_snip = g_d3d12_device;
                ComPtr<ID3D12Device> dref;
                if (!dev_for_snip && InCmdList && SUCCEEDED(InCmdList->GetDevice(IID_PPV_ARGS(&dref)))) dev_for_snip = dref.Get();
                if (dev_for_snip && InParameters && g_direct_dlss.ensure_ready(dev_for_snip, InParameters)) {
                    NVSDK_NGX_Handle* sh = nullptr;
                    NVSDK_NGX_Result sr = g_direct_dlss.CreateFeature(InCmdList, InFeatureID, InParameters, &sh);
                    if (NVSDK_NGX_SUCCEED(sr) && sh) {
                        *OutHandle = sh;
                        direct_snippet = true;
                        r = NVSDK_NGX_Result_Success;
                    }
                }
                if (!direct_snippet) {
                    struct BwSynthHandle { unsigned int id; };
                    auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
                    *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
                    synth_handle = true;
                    r = NVSDK_NGX_Result_Success;
                }
            } else if (InFeatureID == NVSDK_NGX_Feature_FrameGeneration && OutHandle) {
                ID3D12Device* dev_for_snip = g_d3d12_device;
                ComPtr<ID3D12Device> dref;
                if (!dev_for_snip && InCmdList && SUCCEEDED(InCmdList->GetDevice(IID_PPV_ARGS(&dref)))) dev_for_snip = dref.Get();
                if (dev_for_snip && InParameters && g_direct_dlssg.ensure_ready(dev_for_snip, InParameters)) {
                    NVSDK_NGX_Handle* fh = nullptr;
                    NVSDK_NGX_Result fr = g_direct_dlssg.CreateFeature(InCmdList, InFeatureID, InParameters, &fh);
                    if (NVSDK_NGX_SUCCEED(fr) && fh) {
                        *OutHandle = fh;
                        std::lock_guard<std::mutex> lk(g_dlssg_mtx);
                        g_direct_dlssg_handles.insert(fh);
                        r = NVSDK_NGX_Result_Success;
                    }
                }
            } else if (int(InFeatureID) == 13 && OutHandle) {
                ID3D12Device* dev_for_snip = g_d3d12_device;
                ComPtr<ID3D12Device> dref;
                if (!dev_for_snip && InCmdList && SUCCEEDED(InCmdList->GetDevice(IID_PPV_ARGS(&dref)))) dev_for_snip = dref.Get();
                if (dev_for_snip && InParameters && g_direct_dlssd.ensure_ready(dev_for_snip, InParameters)) {
                    NVSDK_NGX_Handle* dh = nullptr;
                    NVSDK_NGX_Result dr = g_direct_dlssd.CreateFeature(InCmdList, InFeatureID, InParameters, &dh);
                    if (NVSDK_NGX_SUCCEED(dr) && dh) {
                        *OutHandle = dh;
                        std::lock_guard<std::mutex> lk(g_dlssd_mtx);
                        g_direct_dlssd_handles.insert(dh);
                        r = NVSDK_NGX_Result_Success;
                    }
                }
            }
        }
    }

    if (NVSDK_NGX_SUCCEED(r) && InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle && *OutHandle) {
        auto inst = std::make_unique<DlssD3D12Instance>();
        inst->handle = *OutHandle;
        inst->owns_synthetic_handle = synth_handle;
        inst->uses_direct_snippet = direct_snippet;
        inst->dev = nullptr;
        if (InCmdList) {
            ComPtr<ID3D12Device> d;
            if (SUCCEEDED(InCmdList->GetDevice(IID_PPV_ARGS(&d))) && d) inst->dev = d.Get();
        }
        if (!inst->dev) inst->dev = g_d3d12_device;
        inst->max_rw = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Width, 0));
        inst->max_rh = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Height, 0));
        inst->ow     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutWidth, 0));
        inst->oh     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutHeight, 0));
        inst->create_flags   = get_param_i(InParameters, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, 0);
        inst->is_hdr         = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0;
        inst->mv_low_res     = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0;
        inst->mv_jittered    = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) != 0;
        inst->depth_inverted = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;
        inst->auto_exposure  = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0;

        inst->preset_intercept = pd.should_intercept || synth_handle;
        inst->requested_preset = pd.preset;
        inst->mode = pd.should_intercept ? pd.mode : EngineMode::PresetK_FP8;

        log_msg("CreateFeature(D3D12 SuperSampling, handle=%p, dev=%p): %dx%d -> %dx%d Preset=%u (PQ=%d) -> %s",
                *OutHandle, inst->dev, inst->max_rw, inst->max_rh, inst->ow, inst->oh, pd.preset, pd.pq,
                inst->preset_intercept ? engine_mode_name(inst->mode) : "STOCK NVIDIA DLSS passthrough");

        // Defer init_runtime() to the first EvaluateFeature() call so we don't allocate/compile
        // NVAPI CUBIN state while Stock CreateFeature's command list is still open in OptiScaler.
        std::lock_guard<std::mutex> lk(g_d12_mtx);
        g_d12_instances[*OutHandle] = std::move(inst);
    }
    g_last_breadcrumb.store("create_d12_returned");
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_EvaluateFeature(
    ID3D12GraphicsCommandList* InCmdList, const NVSDK_NGX_Handle* InFeatureHandle,
    const NVSDK_NGX_Parameter* InParameters, PFN_NVSDK_NGX_ProgressCallback InCallback)
{
    DlssD3D12Instance* inst = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_d12_mtx);
        auto it = g_d12_instances.find(InFeatureHandle);
        if (it != g_d12_instances.end()) inst = it->second.get();
    }

    if (inst && ((inst->preset_intercept && g_use_blackwell.load(std::memory_order_relaxed)) || inst->owns_synthetic_handle)) {
        if (eval_blackwell_d3d12(*inst, InCmdList, InParameters)) {
            return NVSDK_NGX_Result_Success;
        }
        inst->last_was_blackwell = false;
        if (inst->owns_synthetic_handle) return NVSDK_NGX_Result_Success;
    } else if (inst) {
        inst->last_was_blackwell = false;
        if (inst->uses_direct_snippet && g_direct_dlss.EvaluateFeature) {
            return g_direct_dlss.EvaluateFeature(InCmdList, InFeatureHandle, InParameters, InCallback);
        }
    } else {
        if (g_direct_dlssg.EvaluateFeature) {
            bool is_dlssg = false;
            {
                std::lock_guard<std::mutex> lk(g_dlssg_mtx);
                is_dlssg = !g_direct_dlssg_handles.empty() &&
                           (g_direct_dlssg_handles.find(InFeatureHandle) != g_direct_dlssg_handles.end());
            }
            if (is_dlssg) {
                return g_direct_dlssg.EvaluateFeature(InCmdList, InFeatureHandle, InParameters, InCallback);
            }
        }
        if (g_direct_dlssd.EvaluateFeature) {
            bool is_dlssd = false;
            {
                std::lock_guard<std::mutex> lk(g_dlssd_mtx);
                is_dlssd = !g_direct_dlssd_handles.empty() &&
                           (g_direct_dlssd_handles.find(InFeatureHandle) != g_direct_dlssd_handles.end());
            }
            if (is_dlssd) {
                return g_direct_dlssd.EvaluateFeature(InCmdList, InFeatureHandle, InParameters, InCallback);
            }
        }
    }

    auto fn = reinterpret_cast<PFN_D3D12_EvaluateFeature>(bpk_resolve_real_export(35));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InCmdList, InFeatureHandle, InParameters, InCallback);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_ReleaseFeature(NVSDK_NGX_Handle* InHandle) {
    bool was_synth = false, was_direct = false, was_dlssg = false, was_dlssd = false;
    {
        std::lock_guard<std::mutex> lk(g_d12_mtx);
        auto it = g_d12_instances.find(InHandle);
        if (it != g_d12_instances.end()) {
            was_synth  = it->second->owns_synthetic_handle;
            was_direct = it->second->uses_direct_snippet;
            it->second->destroy();
            g_d12_instances.erase(it);
        }
    }
    if (!was_synth && !was_direct) {
        std::lock_guard<std::mutex> lk(g_dlssg_mtx);
        auto it = g_direct_dlssg_handles.find(InHandle);
        if (it != g_direct_dlssg_handles.end()) {
            was_dlssg = true;
            g_direct_dlssg_handles.erase(it);
        }
    }
    if (!was_synth && !was_direct && !was_dlssg) {
        std::lock_guard<std::mutex> lk(g_dlssd_mtx);
        auto it = g_direct_dlssd_handles.find(InHandle);
        if (it != g_direct_dlssd_handles.end()) {
            was_dlssd = true;
            g_direct_dlssd_handles.erase(it);
        }
    }
    if (was_synth) { delete reinterpret_cast<unsigned int*>(InHandle); return NVSDK_NGX_Result_Success; }
    if (was_direct && g_direct_dlss.ReleaseFeature) return g_direct_dlss.ReleaseFeature(InHandle);
    if (was_dlssg && g_direct_dlssg.ReleaseFeature) return g_direct_dlssg.ReleaseFeature(InHandle);
    if (was_dlssd && g_direct_dlssd.ReleaseFeature) return g_direct_dlssd.ReleaseFeature(InHandle);
    auto fn = reinterpret_cast<PFN_D3D12_ReleaseFeature>(bpk_resolve_real_export(44));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InHandle);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Shutdown(void) {
    {
        std::lock_guard<std::mutex> lk(g_d12_mtx);
        for (auto& kv : g_d12_instances) kv.second->destroy();
        g_d12_instances.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_dlssg_mtx);
        g_direct_dlssg_handles.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_dlssd_mtx);
        g_direct_dlssd_handles.clear();
    }
    g_direct_dlssd.shutdown_device(nullptr);
    g_direct_dlssg.shutdown_device(nullptr);
    g_direct_dlss.shutdown_device(nullptr);
    g_d3d12_device = nullptr;

    auto fn = reinterpret_cast<PFN_D3D12_Shutdown>(bpk_resolve_real_export(45));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn();
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Shutdown1(ID3D12Device* InDevice, unsigned int* OutNDevicesLeft) {
    {
        std::lock_guard<std::mutex> lk(g_d12_mtx);
        for (auto it = g_d12_instances.begin(); it != g_d12_instances.end(); ) {
            if (!InDevice || it->second->dev == InDevice) {
                it->second->destroy();
                it = g_d12_instances.erase(it);
            } else {
                ++it;
            }
        }
    }
    g_direct_dlssd.shutdown_device(InDevice);
    g_direct_dlssg.shutdown_device(InDevice);
    g_direct_dlss.shutdown_device(InDevice);
    if (!InDevice || InDevice == g_d3d12_device) g_d3d12_device = nullptr;
    auto fn = reinterpret_cast<PFN_D3D12_Shutdown1>(bpk_resolve_real_export(46));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    unsigned int dummy_left = 0;
    return fn(InDevice, OutNDevicesLeft ? OutNDevicesLeft : &dummy_left);
}

// D3D11 signatures
using PFN_D3D11_Init = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, ID3D11Device*, NVSDK_NGX_Version);
using PFN_D3D11_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, ID3D11Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_D3D11_Init_ProjectID = NVSDK_NGX_Result (NVSDK_CONV*)(
    const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, ID3D11Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_D3D11_CreateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    ID3D11DeviceContext*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_D3D11_EvaluateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    ID3D11DeviceContext*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
using PFN_D3D11_ReleaseFeature = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
using PFN_D3D11_Shutdown = NVSDK_NGX_Result (NVSDK_CONV*)(void);
using PFN_D3D11_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D11Device*, unsigned int*);
using PFN_D3D11_GetCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter**);
using PFN_D3D11_GetDevCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(ID3D11Device*, NVSDK_NGX_Parameter**);

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetCapabilityParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D11_GetCapParams>(bpk_resolve_real_export(21));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, false);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetDeviceCapabilityParameters(ID3D11Device* InDevice, NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D11_GetDevCapParams>(bpk_resolve_real_export(22));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InDevice, OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, false);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_D3D11_GetCapParams>(bpk_resolve_real_export(24));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params(*OutParameters, false);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    ID3D11Device* InDevice, NVSDK_NGX_Version InSDKVersion)
{
    record_init_context(InApplicationId, InApplicationDataPath, nullptr);
    auto fn = reinterpret_cast<PFN_D3D11_Init>(bpk_resolve_real_export(26));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion);
    log_msg("NVSDK_NGX_D3D11_Init(app=%llu, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d11_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init_Ext(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    ID3D11Device* InDevice, NVSDK_NGX_Version InSDKVersion,
    const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(InApplicationId, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_D3D11_Init_Ext>(bpk_resolve_real_export(27));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_D3D11_Init_Ext(app=%llu, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d11_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init_ProjectID(
    const char* InProjectId, NVSDK_NGX_EngineType InEngineType, const char* InEngineVersion,
    const wchar_t* InApplicationDataPath, ID3D11Device* InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(0ull, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_D3D11_Init_ProjectID>(bpk_resolve_real_export(28));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InProjectId, InEngineType, InEngineVersion, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_D3D11_Init_ProjectID(proj=%s, dev=%p, ver=0x%X) -> 0x%08X",
            InProjectId ? InProjectId : "(null)", InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { g_d3d11_device = InDevice; load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_CreateFeature(
    ID3D11DeviceContext* InDevCtx, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle)
{
    PresetDecision pd{};
    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && InParameters) {
        pd = evaluate_preset_decision(InParameters);
        log_preset_hints("D3D11", InParameters, pd);
    }

    NVSDK_NGX_Result r = NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    bool synth_handle = false;
    bool direct_snippet = false;
    bool skip_stock_create = false;
    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept && OutHandle) {
        std::string gpu_nm;
        GpuArch arch = detect_gpu_arch_nvapi(gpu_nm);
        if (arch == GpuArch::SM120 || arch == GpuArch::SM89) {
            bool weights_ok = engine_is_preset_l(pd.mode) ? ensure_model_l_loaded()
                            : engine_is_preset_m(pd.mode) ? ensure_model_m_loaded()
                            : ensure_model_k_loaded();
            if (weights_ok) skip_stock_create = true;
        }
    }
    auto fn = reinterpret_cast<PFN_D3D11_CreateFeature>(bpk_resolve_real_export(18));
    if (skip_stock_create) {
        struct BwSynthHandle { unsigned int id; };
        auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
        *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
        synth_handle = true;
        r = NVSDK_NGX_Result_Success;
    } else {
        ScopedPresetSanitizer sanitizer(InParameters, InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept);
        if (fn) r = fn(InDevCtx, InFeatureID, InParameters, OutHandle);

        if (NVSDK_NGX_FAILED(r) && InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle) {
        ID3D11Device* dev_for_snip = nullptr;
        ComPtr<ID3D11Device> dref;
        if (InDevCtx) { InDevCtx->GetDevice(&dref); dev_for_snip = dref.Get(); }
        if (!dev_for_snip) dev_for_snip = g_d3d11_device;
            if (dev_for_snip && InParameters && g_direct_dlss.ensure_ready_d3d11(dev_for_snip, InParameters)) {
                NVSDK_NGX_Handle* sh = nullptr;
                NVSDK_NGX_Result sr = g_direct_dlss.D11_CreateFeature(InDevCtx, InFeatureID, InParameters, &sh);
                if (NVSDK_NGX_SUCCEED(sr) && sh) {
                    *OutHandle = sh;
                    direct_snippet = true;
                    r = NVSDK_NGX_Result_Success;
                }
            }
            if (!direct_snippet) {
                struct BwSynthHandle { unsigned int id; };
                auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
                *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
                synth_handle = true;
                r = NVSDK_NGX_Result_Success;
            }
        }
    }

    if (NVSDK_NGX_SUCCEED(r) && InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle && *OutHandle) {
        auto inst = std::make_unique<DlssD3D11Instance>();
        inst->handle = *OutHandle;
        inst->owns_synthetic_handle = synth_handle;
        inst->uses_direct_snippet = direct_snippet;
        inst->dev = nullptr;
        if (InDevCtx) {
            ComPtr<ID3D11Device> d;
            InDevCtx->GetDevice(&d);
            if (d) inst->dev = d.Get();
        }
        if (!inst->dev) inst->dev = g_d3d11_device;
        inst->max_rw = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Width, 0));
        inst->max_rh = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Height, 0));
        inst->ow     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutWidth, 0));
        inst->oh     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutHeight, 0));
        inst->create_flags   = get_param_i(InParameters, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, 0);
        inst->is_hdr         = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0;
        inst->mv_low_res     = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0;
        inst->mv_jittered    = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) != 0;
        inst->depth_inverted = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;
        inst->auto_exposure  = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0;

        inst->preset_intercept = pd.should_intercept || synth_handle;
        inst->requested_preset = pd.preset;
        inst->mode = pd.should_intercept ? pd.mode : EngineMode::PresetK_FP8;

        log_msg("CreateFeature(D3D11 SuperSampling, handle=%p, dev=%p): %dx%d -> %dx%d Preset=%u (PQ=%d) -> %s",
                *OutHandle, inst->dev, inst->max_rw, inst->max_rh, inst->ow, inst->oh, pd.preset, pd.pq,
                inst->preset_intercept ? engine_mode_name(inst->mode) : "STOCK NVIDIA DLSS passthrough");

        // Defer init_runtime() to the first EvaluateFeature() call on the live render context.
        std::lock_guard<std::mutex> lk(g_d11_mtx);
        g_d11_instances[*OutHandle] = std::move(inst);
    }
    g_last_breadcrumb.store("create_d11_returned");
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_EvaluateFeature(
    ID3D11DeviceContext* InDevCtx, const NVSDK_NGX_Handle* InFeatureHandle,
    const NVSDK_NGX_Parameter* InParameters, PFN_NVSDK_NGX_ProgressCallback InCallback)
{
    DlssD3D11Instance* inst = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_d11_mtx);
        auto it = g_d11_instances.find(InFeatureHandle);
        if (it != g_d11_instances.end()) inst = it->second.get();
    }
    if (inst && ((inst->preset_intercept && g_use_blackwell.load(std::memory_order_relaxed)) || inst->owns_synthetic_handle)) {
        if (eval_blackwell_d3d11(*inst, InDevCtx, InParameters)) {
            return NVSDK_NGX_Result_Success;
        }
        inst->last_was_blackwell = false;
        if (inst->owns_synthetic_handle) return NVSDK_NGX_Result_Success;
    } else if (inst) {
        inst->last_was_blackwell = false;
        if (inst->uses_direct_snippet && g_direct_dlss.D11_EvaluateFeature) {
            return g_direct_dlss.D11_EvaluateFeature(InDevCtx, InFeatureHandle, InParameters, InCallback);
        }
    }
    auto fn = reinterpret_cast<PFN_D3D11_EvaluateFeature>(bpk_resolve_real_export(20));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InDevCtx, InFeatureHandle, InParameters, InCallback);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_ReleaseFeature(NVSDK_NGX_Handle* InHandle) {
    bool was_synth = false, was_direct = false;
    {
        std::lock_guard<std::mutex> lk(g_d11_mtx);
        auto it = g_d11_instances.find(InHandle);
        if (it != g_d11_instances.end()) {
            was_synth  = it->second->owns_synthetic_handle;
            was_direct = it->second->uses_direct_snippet;
            it->second->destroy();
            g_d11_instances.erase(it);
        }
    }
    if (was_synth) { delete reinterpret_cast<unsigned int*>(InHandle); return NVSDK_NGX_Result_Success; }
    if (was_direct && g_direct_dlss.D11_ReleaseFeature) return g_direct_dlss.D11_ReleaseFeature(InHandle);
    auto fn = reinterpret_cast<PFN_D3D11_ReleaseFeature>(bpk_resolve_real_export(29));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InHandle);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown(void) {
    {
        std::lock_guard<std::mutex> lk(g_d11_mtx);
        for (auto& kv : g_d11_instances) kv.second->destroy();
        g_d11_instances.clear();
    }
    g_direct_dlss.shutdown_device_d3d11(nullptr);
    g_d3d11_device = nullptr;
    auto fn = reinterpret_cast<PFN_D3D11_Shutdown>(bpk_resolve_real_export(30));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn();
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown1(ID3D11Device* InDevice, unsigned int* OutNDevicesLeft) {
    {
        std::lock_guard<std::mutex> lk(g_d11_mtx);
        for (auto it = g_d11_instances.begin(); it != g_d11_instances.end(); ) {
            if (!InDevice || it->second->dev == InDevice) {
                it->second->destroy();
                it = g_d11_instances.erase(it);
            } else {
                ++it;
            }
        }
    }
    g_direct_dlss.shutdown_device_d3d11(InDevice);
    if (!InDevice || InDevice == g_d3d11_device) g_d3d11_device = nullptr;
    auto fn = reinterpret_cast<PFN_D3D11_Shutdown1>(bpk_resolve_real_export(31));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    unsigned int dummy_left = 0;
    return fn(InDevice, OutNDevicesLeft ? OutNDevicesLeft : &dummy_left);
}

// =============================================================================
// 7. Intercepted Vulkan NGX Exports (Core ABI verified against nvsdk_ngx_s.lib)
// =============================================================================
using PFN_VK_Init = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, NVSDK_NGX_Version);
using PFN_VK_Init_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
    NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_VK_Init_Ext2 = NVSDK_NGX_Result (NVSDK_CONV*)(
    unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
    PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
    NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_VK_Init_ProjectID = NVSDK_NGX_Result (NVSDK_CONV*)(
    const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*,
    VkInstance, VkPhysicalDevice, VkDevice,
    NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_VK_Init_ProjectID_Ext = NVSDK_NGX_Result (NVSDK_CONV*)(
    const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*,
    VkInstance, VkPhysicalDevice, VkDevice,
    PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
    NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
using PFN_VK_CreateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    VkCommandBuffer, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_VK_CreateFeature1 = NVSDK_NGX_Result (NVSDK_CONV*)(
    VkDevice, VkCommandBuffer, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PFN_VK_EvaluateFeature = NVSDK_NGX_Result (NVSDK_CONV*)(
    VkCommandBuffer, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, PFN_NVSDK_NGX_ProgressCallback);
using PFN_VK_ReleaseFeature = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Handle*);
using PFN_VK_Shutdown = NVSDK_NGX_Result (NVSDK_CONV*)(void);
using PFN_VK_Shutdown1 = NVSDK_NGX_Result (NVSDK_CONV*)(VkDevice, unsigned int*);
using PFN_VK_GetCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(NVSDK_NGX_Parameter**);
using PFN_VK_GetDevCapParams = NVSDK_NGX_Result (NVSDK_CONV*)(VkDevice, NVSDK_NGX_Parameter**);
using PFN_VK_GetFeatReqs = NVSDK_NGX_Result (NVSDK_CONV*)(
    VkInstance, VkPhysicalDevice, const NVSDK_NGX_FeatureDiscoveryInfo*, NVSDK_NGX_FeatureRequirement*);
using PFN_VK_GetFeatDevExts = NVSDK_NGX_Result (NVSDK_CONV*)(
    VkInstance, VkPhysicalDevice, const NVSDK_NGX_FeatureDiscoveryInfo*, uint32_t*, VkExtensionProperties**);

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
    VkInstance Instance, VkPhysicalDevice PhysicalDevice,
    const NVSDK_NGX_FeatureDiscoveryInfo* Discovery,
    uint32_t* OutExtensionCount, VkExtensionProperties** OutExtensionProperties)
{
    if (Discovery && Discovery->ApplicationDataPath) {
        record_init_context(Discovery->Identifier.v.ApplicationId, Discovery->ApplicationDataPath, Discovery->FeatureInfo);
    }
    auto fn = reinterpret_cast<PFN_VK_GetFeatDevExts>(bpk_resolve_real_export(61));
    NVSDK_NGX_Result r = fn ? fn(Instance, PhysicalDevice, Discovery, OutExtensionCount, OutExtensionProperties)
                            : NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    if (NVSDK_NGX_FAILED(r) && Discovery && Discovery->FeatureID == NVSDK_NGX_Feature_SuperSampling) {
        static VkExtensionProperties s_fallback_exts[4] = {
            { "VK_NVX_binary_import", 1u },
            { "VK_NVX_image_view_handle", 1u },
            { "VK_KHR_buffer_device_address", 1u },
            { "VK_KHR_push_descriptor", 1u },
        };
        if (OutExtensionCount) *OutExtensionCount = 4u;
        if (OutExtensionProperties) *OutExtensionProperties = s_fallback_exts;
        r = NVSDK_NGX_Result_Success;
    }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureRequirements(
    VkInstance Instance, VkPhysicalDevice PhysicalDevice,
    const NVSDK_NGX_FeatureDiscoveryInfo* Discovery,
    NVSDK_NGX_FeatureRequirement* OutSupported)
{
    if (Discovery && Discovery->ApplicationDataPath) {
        record_init_context(Discovery->Identifier.v.ApplicationId, Discovery->ApplicationDataPath, Discovery->FeatureInfo);
    }
    auto fn = reinterpret_cast<PFN_VK_GetFeatReqs>(bpk_resolve_real_export(63));
    NVSDK_NGX_Result r = fn ? fn(Instance, PhysicalDevice, Discovery, OutSupported)
                            : NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    if (OutSupported && Discovery && (NVSDK_NGX_FAILED(r) || OutSupported->FeatureSupported != NVSDK_NGX_FeatureSupportResult_Supported)) {
        if (Discovery->FeatureID == NVSDK_NGX_Feature_SuperSampling ||
            Discovery->FeatureID == NVSDK_NGX_Feature_FrameGeneration ||
            int(Discovery->FeatureID) == 13)
        {
            OutSupported->FeatureSupported = NVSDK_NGX_FeatureSupportResult_Supported;
            if (OutSupported->MinHWArchitecture == 0) OutSupported->MinHWArchitecture = 0x160u;
            if (OutSupported->MinOSVersion[0] == '\0') std::strcpy(OutSupported->MinOSVersion, "10.0.19041");
            r = NVSDK_NGX_Result_Success;
        }
    }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetCapabilityParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_VK_GetCapParams>(bpk_resolve_real_export(59));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params_vk(*OutParameters, VK_NULL_HANDLE);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetDeviceCapabilityParameters(VkDevice InDevice, NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_VK_GetDevCapParams>(bpk_resolve_real_export(60));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InDevice, OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params_vk(*OutParameters, InDevice);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetParameters(NVSDK_NGX_Parameter** OutParameters) {
    auto fn = reinterpret_cast<PFN_VK_GetCapParams>(bpk_resolve_real_export(64));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(OutParameters);
    if (NVSDK_NGX_SUCCEED(r) && OutParameters && *OutParameters) patch_capability_params_vk(*OutParameters, VK_NULL_HANDLE);
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    VkInstance InInstance, VkPhysicalDevice InPD, VkDevice InDevice, NVSDK_NGX_Version InSDKVersion)
{
    record_init_context(InApplicationId, InApplicationDataPath, nullptr);
    auto fn = reinterpret_cast<PFN_VK_Init>(bpk_resolve_real_export(66));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InInstance, InPD, InDevice, InSDKVersion);
    log_msg("NVSDK_NGX_VULKAN_Init(app=%llu, inst=%p, pd=%p, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InInstance, InPD, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { record_vk_device_context(InInstance, InPD, InDevice, nullptr, nullptr); load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_Ext(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    VkInstance InInstance, VkPhysicalDevice InPD, VkDevice InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(InApplicationId, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_VK_Init_Ext>(bpk_resolve_real_export(67));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InInstance, InPD, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_VULKAN_Init_Ext(app=%llu, inst=%p, pd=%p, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InInstance, InPD, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { record_vk_device_context(InInstance, InPD, InDevice, nullptr, nullptr); load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_Ext2(
    unsigned long long InApplicationId, const wchar_t* InApplicationDataPath,
    VkInstance InInstance, VkPhysicalDevice InPD, VkDevice InDevice,
    PFN_vkGetInstanceProcAddr InGIPA, PFN_vkGetDeviceProcAddr InGDPA,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(InApplicationId, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_VK_Init_Ext2>(bpk_resolve_real_export(68));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InApplicationId, InApplicationDataPath, InInstance, InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_VULKAN_Init_Ext2(app=%llu, inst=%p, pd=%p, dev=%p, ver=0x%X) -> 0x%08X",
            InApplicationId, InInstance, InPD, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { record_vk_device_context(InInstance, InPD, InDevice, InGIPA, InGDPA); load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_ProjectID(
    const char* InProjectId, NVSDK_NGX_EngineType InEngineType, const char* InEngineVersion,
    const wchar_t* InApplicationDataPath, VkInstance InInstance, VkPhysicalDevice InPD, VkDevice InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(0ull, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_VK_Init_ProjectID>(bpk_resolve_real_export(69));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InProjectId, InEngineType, InEngineVersion, InApplicationDataPath, InInstance, InPD, InDevice, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_VULKAN_Init_ProjectID(proj=%s, inst=%p, pd=%p, dev=%p, ver=0x%X) -> 0x%08X",
            InProjectId ? InProjectId : "(null)", InInstance, InPD, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { record_vk_device_context(InInstance, InPD, InDevice, nullptr, nullptr); load_config_once(); }
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_ProjectID_Ext(
    const char* InProjectId, NVSDK_NGX_EngineType InEngineType, const char* InEngineVersion,
    const wchar_t* InApplicationDataPath, VkInstance InInstance, VkPhysicalDevice InPD, VkDevice InDevice,
    PFN_vkGetInstanceProcAddr InGIPA, PFN_vkGetDeviceProcAddr InGDPA,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo* InFeatureInfo)
{
    record_init_context(0ull, InApplicationDataPath, InFeatureInfo);
    auto fn = reinterpret_cast<PFN_VK_Init_ProjectID_Ext>(bpk_resolve_real_export(70));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(InProjectId, InEngineType, InEngineVersion, InApplicationDataPath,
                            InInstance, InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
    log_msg("NVSDK_NGX_VULKAN_Init_ProjectID_Ext(proj=%s, inst=%p, pd=%p, dev=%p, ver=0x%X) -> 0x%08X",
            InProjectId ? InProjectId : "(null)", InInstance, InPD, InDevice, unsigned(InSDKVersion), unsigned(r));
    if (NVSDK_NGX_SUCCEED(r)) { record_vk_device_context(InInstance, InPD, InDevice, InGIPA, InGDPA); load_config_once(); }
    return r;
}

static NVSDK_NGX_Result vulkan_create_feature_impl(
    VkDevice InDevice, VkCommandBuffer InCmdBuffer, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle, bool use_create1)
{
    PresetDecision pd{};
    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && InParameters) {
        pd = evaluate_preset_decision(InParameters);
        log_preset_hints("Vulkan", InParameters, pd);
    }

    VkDeviceContext vk_ctx{};
    bool has_vk_ctx = lookup_vk_device_context(InDevice, vk_ctx);

    NVSDK_NGX_Result r = NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    bool synth_handle = false;
    bool direct_snippet = false;
    bool skip_stock_create = false;

    if (InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept && OutHandle && has_vk_ctx) {
        std::string gpu_nm;
        GpuArch arch = detect_gpu_arch_nvapi(gpu_nm);
        if (arch == GpuArch::SM120 || arch == GpuArch::SM89) {
            odd_vk::VkFuncs probe_vk{};
            bool vk_ok = probe_vk.load(vk_ctx.inst, vk_ctx.dev, vk_ctx.gipa, vk_ctx.gdpa);
            bool weights_ok = vk_ok && (engine_is_preset_m(pd.mode) ? ensure_model_m_loaded() : ensure_model_k_loaded());
            if (weights_ok) skip_stock_create = true;
        }
    }

    if (skip_stock_create) {
        struct BwSynthHandle { unsigned int id; };
        auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
        *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
        synth_handle = true;
        r = NVSDK_NGX_Result_Success;
    } else {
        ScopedPresetSanitizer sanitizer(InParameters, InFeatureID == NVSDK_NGX_Feature_SuperSampling && pd.should_intercept);
        if (use_create1) {
            auto fn1 = reinterpret_cast<PFN_VK_CreateFeature1>(bpk_resolve_real_export(56));
            if (fn1) r = fn1(InDevice, InCmdBuffer, InFeatureID, InParameters, OutHandle);
        } else {
            auto fn0 = reinterpret_cast<PFN_VK_CreateFeature>(bpk_resolve_real_export(55));
            if (fn0) r = fn0(InCmdBuffer, InFeatureID, InParameters, OutHandle);
        }

        if (NVSDK_NGX_FAILED(r) && InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle) {
            if (has_vk_ctx && InParameters && g_direct_dlss.ensure_ready_vulkan(vk_ctx, InParameters)) {
                NVSDK_NGX_Handle* sh = nullptr;
                NVSDK_NGX_Result sr = (use_create1 && g_direct_dlss.VK_CreateFeature1)
                    ? g_direct_dlss.VK_CreateFeature1(InDevice, InCmdBuffer, InFeatureID, InParameters, &sh)
                    : (g_direct_dlss.VK_CreateFeature ? g_direct_dlss.VK_CreateFeature(InCmdBuffer, InFeatureID, InParameters, &sh)
                                                      : NVSDK_NGX_Result_FAIL_FeatureNotSupported);
                if (NVSDK_NGX_SUCCEED(sr) && sh) {
                    *OutHandle = sh;
                    direct_snippet = true;
                    r = NVSDK_NGX_Result_Success;
                }
            }
            if (!direct_snippet && has_vk_ctx) {
                odd_vk::VkFuncs probe_vk{};
                if (probe_vk.load(vk_ctx.inst, vk_ctx.dev, vk_ctx.gipa, vk_ctx.gdpa)) {
                    struct BwSynthHandle { unsigned int id; };
                    auto* sh = new BwSynthHandle{ g_synth_handle_id.fetch_add(1) };
                    *OutHandle = reinterpret_cast<NVSDK_NGX_Handle*>(sh);
                    synth_handle = true;
                    r = NVSDK_NGX_Result_Success;
                }
            }
        }
    }

    if (NVSDK_NGX_SUCCEED(r) && InFeatureID == NVSDK_NGX_Feature_SuperSampling && OutHandle && *OutHandle) {
        auto inst = std::make_unique<DlssVulkanInstance>();
        inst->handle = *OutHandle;
        inst->owns_synthetic_handle = synth_handle;
        inst->uses_direct_snippet = direct_snippet;
        inst->vk_ctx = vk_ctx;
        inst->max_rw = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Width, 0));
        inst->max_rh = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_Height, 0));
        inst->ow     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutWidth, 0));
        inst->oh     = int(get_param_ui(InParameters, NVSDK_NGX_Parameter_OutHeight, 0));
        inst->create_flags   = get_param_i(InParameters, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, 0);
        inst->is_hdr         = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0;
        inst->mv_low_res     = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0;
        inst->mv_jittered    = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) != 0;
        inst->depth_inverted = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) != 0;
        inst->auto_exposure  = (inst->create_flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0;

        inst->preset_intercept = pd.should_intercept || synth_handle;
        inst->requested_preset = pd.preset;
        inst->mode = pd.should_intercept ? pd.mode : EngineMode::PresetK_FP8;

        log_msg("CreateFeature(Vulkan SuperSampling, handle=%p, dev=%p): %dx%d -> %dx%d Preset=%u (PQ=%d) -> %s",
                *OutHandle, inst->vk_ctx.dev, inst->max_rw, inst->max_rh, inst->ow, inst->oh, pd.preset, pd.pq,
                inst->preset_intercept ? engine_mode_name(inst->mode) : "STOCK NVIDIA DLSS passthrough");

        std::lock_guard<std::mutex> lk(g_vk_mtx);
        g_vk_instances[*OutHandle] = std::move(inst);
    }
    g_last_breadcrumb.store("create_vk_returned");
    return r;
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature(
    VkCommandBuffer InCmdBuffer, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle)
{
    return vulkan_create_feature_impl(VK_NULL_HANDLE, InCmdBuffer, InFeatureID, InParameters, OutHandle, false);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature1(
    VkDevice InDevice, VkCommandBuffer InCmdBuffer, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter* InParameters, NVSDK_NGX_Handle** OutHandle)
{
    return vulkan_create_feature_impl(InDevice, InCmdBuffer, InFeatureID, InParameters, OutHandle, true);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_EvaluateFeature(
    VkCommandBuffer InCmdBuffer, const NVSDK_NGX_Handle* InFeatureHandle,
    const NVSDK_NGX_Parameter* InParameters, PFN_NVSDK_NGX_ProgressCallback InCallback)
{
    DlssVulkanInstance* inst = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vk_mtx);
        auto it = g_vk_instances.find(InFeatureHandle);
        if (it != g_vk_instances.end()) inst = it->second.get();
    }
    if (inst && ((inst->preset_intercept && g_use_blackwell.load(std::memory_order_relaxed)) || inst->owns_synthetic_handle)) {
        if (eval_blackwell_vulkan(*inst, InCmdBuffer, InParameters)) {
            return NVSDK_NGX_Result_Success;
        }
        inst->last_was_blackwell = false;
        if (inst->owns_synthetic_handle) return NVSDK_NGX_Result_Success;
    } else if (inst) {
        inst->last_was_blackwell = false;
        if (inst->uses_direct_snippet && g_direct_dlss.VK_EvaluateFeature) {
            return g_direct_dlss.VK_EvaluateFeature(InCmdBuffer, InFeatureHandle, InParameters, InCallback);
        }
    }
    auto fn = reinterpret_cast<PFN_VK_EvaluateFeature>(bpk_resolve_real_export(58));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InCmdBuffer, InFeatureHandle, InParameters, InCallback);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle* InHandle) {
    bool was_synth = false, was_direct = false;
    {
        std::lock_guard<std::mutex> lk(g_vk_mtx);
        auto it = g_vk_instances.find(InHandle);
        if (it != g_vk_instances.end()) {
            was_synth  = it->second->owns_synthetic_handle;
            was_direct = it->second->uses_direct_snippet;
            it->second->destroy();
            g_vk_instances.erase(it);
        }
    }
    if (was_synth) { delete reinterpret_cast<unsigned int*>(InHandle); return NVSDK_NGX_Result_Success; }
    if (was_direct && g_direct_dlss.VK_ReleaseFeature) return g_direct_dlss.VK_ReleaseFeature(InHandle);
    auto fn = reinterpret_cast<PFN_VK_ReleaseFeature>(bpk_resolve_real_export(71));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn(InHandle);
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Shutdown(void) {
    {
        std::lock_guard<std::mutex> lk(g_vk_mtx);
        for (auto& kv : g_vk_instances) kv.second->destroy();
        g_vk_instances.clear();
    }
    g_direct_dlss.shutdown_device_vulkan(VK_NULL_HANDLE);
    {
        std::lock_guard<std::mutex> lk(g_vk_ctx_mtx);
        g_vk_devices.clear();
        g_last_vk_device = VK_NULL_HANDLE;
    }
    auto fn = reinterpret_cast<PFN_VK_Shutdown>(bpk_resolve_real_export(73));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    return fn();
}

NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Shutdown1(VkDevice InDevice, unsigned int* OutNDevicesLeft) {
    {
        std::lock_guard<std::mutex> lk(g_vk_mtx);
        for (auto it = g_vk_instances.begin(); it != g_vk_instances.end(); ) {
            if (!InDevice || it->second->vk_ctx.dev == InDevice) {
                it->second->destroy();
                it = g_vk_instances.erase(it);
            } else {
                ++it;
            }
        }
    }
    g_direct_dlss.shutdown_device_vulkan(InDevice);
    {
        std::lock_guard<std::mutex> lk(g_vk_ctx_mtx);
        if (!InDevice) {
            g_vk_devices.clear();
            g_last_vk_device = VK_NULL_HANDLE;
        } else {
            g_vk_devices.erase(InDevice);
            if (g_last_vk_device == InDevice) {
                g_last_vk_device = g_vk_devices.empty() ? VK_NULL_HANDLE : g_vk_devices.begin()->first;
            }
        }
    }
    auto fn = reinterpret_cast<PFN_VK_Shutdown1>(bpk_resolve_real_export(74));
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    unsigned int dummy_left = 0;
    return fn(InDevice, OutNDevicesLeft ? OutNDevicesLeft : &dummy_left);
}

// =============================================================================
// 8. OptiScaler Custom Upscaler Plugin API (OptiPluginInit + Snippet Version)
// =============================================================================
static void opti_load_settings() {
    if (!g_opti_api || !g_opti_plugin) return;
    int32_t preset = g_opti_api->GetInt(g_opti_plugin, "Preset", 0);
    if (preset < 0 || preset >= kOptiPresetCount) preset = 0;
    g_opti_preset_idx.store(preset, std::memory_order_relaxed);
    bool en = g_opti_api->GetBool(g_opti_plugin, "Enabled", true);
    g_use_blackwell.store(en, std::memory_order_relaxed);
    g_opti_unsaved = false;
}

static void draw_odd_dlss_tab(void* /*userData*/) {
    if (!g_opti_api || !g_opti_plugin) return;
    const OptiPluginApi* a = g_opti_api;

    a->Section("ODD DLSS v2.0 — Preset Selection");

    int32_t cur = g_opti_preset_idx.load(std::memory_order_relaxed);
    if (a->Combo("Preset", &cur, kOptiPresetNames, kOptiPresetCount, nullptr)) {
        if (cur < 0 || cur >= kOptiPresetCount) cur = 0;
        g_opti_preset_idx.store(cur, std::memory_order_relaxed);
        a->SetInt(g_opti_plugin, "Preset", cur);
        g_opti_unsaved = true;
        if (OPTI_API_HAS(a, ReInitUpscalers)) {
            a->ReInitUpscalers(g_opti_plugin);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "Switched preset to '%s'", kOptiPresetNames[cur]);
        a->Log(g_opti_plugin, OptiLog_Info, msg);
    }
    a->ItemTooltip("Choose the active ODD DLSS FP8 neural upscaling preset.\nApplies immediately on the next frame.");

    if (cur >= 0 && cur < kOptiPresetCount) {
        a->TextDisabled(kOptiPresetDescs[cur]);
    }

    a->Spacing();
    bool en = g_use_blackwell.load(std::memory_order_relaxed);
    if (a->Checkbox("Enable ODD DLSS", &en)) {
        g_use_blackwell.store(en, std::memory_order_relaxed);
        a->SetBool(g_opti_plugin, "Enabled", en);
        g_opti_unsaved = true;
    }
    a->ItemTooltip("Uncheck to fall back to stock NVIDIA DLSS (when available) for A/B comparison.");

    a->Section("Live Status");
    {
        std::lock_guard<std::mutex> lk(g_status_mtx);
        char line[256];
        snprintf(line, sizeof(line), "Active Engine: %s (%s)", g_status_engine.c_str(), g_status_api.c_str());
        a->Text(line);
        snprintf(line, sizeof(line), "Resolution: %s | GPU: %s", g_status_res.c_str(), g_status_gpu.c_str());
        a->TextDisabled(line);
    }
    {
        char wline[256];
        snprintf(wline, sizeof(wline), "Weights Cached: K=%s  M=%s  L=%s",
                 g_model_k_loaded ? "Ready" : "On-demand",
                 g_model_m_loaded ? "Ready" : "On-demand",
                 g_model_l_loaded ? "Ready" : "On-demand");
        a->TextDisabled(wline);
    }

    a->Section("Settings");
    if (g_opti_unsaved) {
        a->TextColored(1.0f, 0.8f, 0.0f, 1.0f, "Unsaved changes (click Save or OptiScaler's Save INI)");
    } else {
        a->TextDisabled("Settings saved in OptiScaler.ini [Plugin.ODD DLSS]");
    }
    a->Spacing();
    if (a->Button("Apply Now")) {
        if (OPTI_API_HAS(a, ReInitUpscalers)) a->ReInitUpscalers(g_opti_plugin);
    }
    a->SameLine();
    if (a->Button("Save")) {
        if (a->SaveSettings(g_opti_plugin)) {
            g_opti_unsaved = false;
            a->Log(g_opti_plugin, OptiLog_Info, "Saved ODD DLSS settings to OptiScaler.ini");
        }
    }
    a->SameLine();
    if (a->Button("Reload")) {
        opti_load_settings();
        if (OPTI_API_HAS(a, ReInitUpscalers)) a->ReInitUpscalers(g_opti_plugin);
    }
    a->SameLine();
    if (a->Button("Defaults")) {
        a->ResetValue(g_opti_plugin, "Preset");
        a->ResetValue(g_opti_plugin, "Enabled");
        opti_load_settings();
        g_opti_unsaved = true;
        if (OPTI_API_HAS(a, ReInitUpscalers)) a->ReInitUpscalers(g_opti_plugin);
    }
}

uint32_t NVSDK_NGX_GetSnippetVersion(void) {
    return 0x00020000u; // ODD DLSS v2.0.0
}

bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin) {
    if (!api || !plugin) return false;
    g_opti_api = api;
    g_opti_plugin = plugin;
    g_opti_plugin_active.store(true, std::memory_order_relaxed);
    opti_load_settings();
    if (api->RegisterTab) {
        api->RegisterTab(plugin, "ODD DLSS", "Blackwell/Ada FP8 DLSS 4 & 4.5 (K / M / L)", draw_odd_dlss_tab, nullptr);
    }
    if (api->Log) {
        int32_t cur = g_opti_preset_idx.load(std::memory_order_relaxed);
        char msg[128];
        snprintf(msg, sizeof(msg), "ODD DLSS v2.0 initialized (Preset='%s')",
                 (cur >= 0 && cur < kOptiPresetCount) ? kOptiPresetNames[cur] : "K (FP8)");
        api->Log(plugin, OptiLog_Info, msg);
    }
    log_msg("OptiPluginInit succeeded (OptiScaler API v%u, Preset='%s')",
            api->version,
            kOptiPresetNames[std::clamp(g_opti_preset_idx.load(std::memory_order_relaxed), 0, kOptiPresetCount - 1)]);
    return true;
}

} // extern "C"

BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID /*lpvReserved*/) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
        g_self_module = hinstDLL;
        wchar_t path[MAX_PATH] = {};
        if (GetModuleFileNameW(hinstDLL, path, MAX_PATH) > 0) {
            g_self_path = path;
            g_self_dir = get_parent_dir(g_self_path);
        }
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        if (g_log_fp) { fclose(g_log_fp); g_log_fp = nullptr; }
    }
    return TRUE;
}
