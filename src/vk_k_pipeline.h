#pragma once
// Pure Vulkan + VK_NVX_binary_import / VK_NVX_image_view_handle Native CUBIN Pipeline
// for Blackwell SM 12.0 & Ada SM 8.9 Preset K (reuses the exact embedded CUBINs).
// Dispatches all Preset K kernels directly onto the game's VkCommandBuffer with
// zero CopyIn, zero CopyOut, zero private VkQueue, and zero Vulkan SDK dependency.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>

#include "vk_minimal.h"
#include "k_cubin_args.h"
#include "k_pack_sm120.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpk {

class VkKPipeline {
public:
    static constexpr int kNumTimestamps = 15; // 14 stages -> 15 marks (0..14)

    ~VkKPipeline() { destroy(); }

    bool init(VkInstance inst, VkPhysicalDevice pd, VkDevice dev,
              PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
              const ModelK& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size,
              int sm_count = 0,
              bool use_fp8 = true, bool use_fast_l_tex = false,
              bool apply_fp8_heuristics = true, bool use_l_quad_tex = false, bool fast_mode = false)
    {
        destroy();
        if (!inst || !pd || !dev || !cubin_data || cubin_size == 0) return false;
        if (!vk_.load(inst, dev, gipa, gdpa)) return false;

        inst_ = inst;
        pd_   = pd;
        dev_  = dev;
        vk_.GetPhysicalDeviceMemoryProperties(pd_, &mem_props_);

        use_fp8_ = use_fp8;
        fast_mode_ = fast_mode;
        use_ctap_tex_ = true;
        use_fast_l_tex_ = (!fast_mode && use_fast_l_tex);
        use_l_quad_tex_ = (!fast_mode && !use_fast_l_tex && use_l_quad_tex);
        apply_fp8_heuristics_ = apply_fp8_heuristics;

        // 1. Load CUBIN module via VK_NVX_binary_import
        VkCuModuleCreateInfoNVX mci{ VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX };
        mci.dataSize = size_t(cubin_size);
        mci.pData    = cubin_data;
        if (vk_.CreateCuModuleNVX(dev_, &mci, nullptr, &cu_mod_) != VK_SUCCESS || !cu_mod_) {
            destroy();
            return false;
        }

        auto load_fn = [&](VkCuFunctionNVX& dst, const char* name) -> bool {
            VkCuFunctionCreateInfoNVX fci{ VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX };
            fci.module = cu_mod_;
            fci.pName  = name;
            return (vk_.CreateCuFunctionNVX(dev_, &fci, nullptr, &dst) == VK_SUCCESS && dst != VK_NULL_HANDLE);
        };

        struct KernelSpec { VkCuFunctionNVX* dst; const char* name; };
        const KernelSpec required[] = {
            { &fn_clear_,            "bpk_clear_temporal" },
            { &fn_expo_,             "bpk_exposure_fused" },
            { &fn_out_color_,        "bpk_out_color" },
            { &fn_in_tiled_,         "bpk_in_tiled_color" },
            { &fn_in_tiled_hdr_,     "bpk_in_tiled_color_hdr" },
            { &fn_stage_[0],         "bpk_stage_e0" },
            { &fn_stage_[1],         "bpk_stage_e1" },
            { &fn_stage_[2],         "bpk_stage_e2" },
            { &fn_stage_[3],         "bpk_stage_e3" },
            { &fn_stage_[4],         "bpk_stage_e4" },
            { &fn_stage_[5],         "bpk_stage_m" },
            { &fn_stage_[6],         "bpk_stage_d4" },
            { &fn_stage_[7],         "bpk_stage_d3" },
            { &fn_stage_[8],         "bpk_stage_d2" },
            { &fn_stage_[9],         "bpk_stage_d1" },
            { &fn_stage_[10],        "bpk_stage_d0" },
            { &fn_out_pix_,          "bpk_out_pixel_c" },
            { &fn_out_pix_hdr_f16_,  "bpk_out_pixel_c_hdr_f16" },
        };
        for (const auto& sp : required) {
            if (!load_fn(*sp.dst, sp.name)) { destroy(); return false; }
        }

        // Optional specialized kernels
        load_fn(fn_out_pix_hdr_r11_, "bpk_out_pixel_c_hdr_r11g11b10");
        if (fast_mode_) {
            load_fn(fn_in_tiled_hdr_fast_,    "bpk_in_tiled_color_hdr_fast");
            load_fn(fn_out_pix_fast_,         "bpk_out_pixel_c_fast");
            load_fn(fn_out_pix_hdr_f16_fast_, "bpk_out_pixel_c_hdr_f16_fast");
            load_fn(fn_out_pix_hdr_r11_fast_, "bpk_out_pixel_c_hdr_r11g11b10_fast");
            if (!fn_out_pix_hdr_f16_fast_) fast_mode_ = false;
        }

        persist_ctas_ = (sm_count >= 12) ? std::min(32, std::max(12, sm_count - 2)) : 16;
        for (int i = 0; i < 11; ++i) {
            stage_g_[i] = 1;
            stage_bx_[i] = 128;
            fn_stage_w2_[i] = VK_NULL_HANDLE;
        }
        if (use_fp8_) {
            stage_g_[0] = 2; stage_g_[1] = 2; stage_g_[9] = 2; stage_g_[10] = 2;
            load_fn(fn_persist_mid_, "bpk_stage_persist_e4md4_w2_fp8");
            struct OptSpec { int idx; const char* name; bool always; };
            const OptSpec fp8_opts[] = {
                { 4, "bpk_stage_e4_w2_fp8", false },
                { 5, "bpk_stage_m_w2_fp8",  true  },
                { 6, "bpk_stage_d4_w2_fp8", false },
            };
            for (const auto& op : fp8_opts) {
                VkCuFunctionNVX h_opt = VK_NULL_HANDLE;
                if (load_fn(h_opt, op.name)) {
                    if (op.always) {
                        if (fn_stage_[op.idx]) vk_.DestroyCuFunctionNVX(dev_, fn_stage_[op.idx], nullptr);
                        fn_stage_[op.idx] = h_opt;
                        stage_bx_[op.idx] = 256;
                    } else {
                        fn_stage_w2_[op.idx] = h_opt;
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
                VkCuFunctionNVX h_opt = VK_NULL_HANDLE;
                if (load_fn(h_opt, op.name)) {
                    if (fn_stage_[op.idx]) vk_.DestroyCuFunctionNVX(dev_, fn_stage_[op.idx], nullptr);
                    fn_stage_[op.idx] = h_opt;
                    stage_bx_[op.idx] = op.bx;
                    stage_g_[op.idx] = op.g;
                }
            }
        }

        // 2. Samplers (linear clamp for internal histories/ctap, point clamp for game inputs)
        {
            VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
            sci.magFilter = VK_FILTER_LINEAR;
            sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxAnisotropy = 1.0f;
            sci.minLod = 0.0f;
            sci.maxLod = VK_LOD_CLAMP_NONE;
            if (vk_.CreateSampler(dev_, &sci, nullptr, &smp_linear_) != VK_SUCCESS) { destroy(); return false; }

            sci.magFilter = VK_FILTER_NEAREST;
            sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.maxLod = 0.0f;
            if (vk_.CreateSampler(dev_, &sci, nullptr, &smp_point_) != VK_SUCCESS) { destroy(); return false; }
        }

        // 3. Pack weights & stage for Frame-0 in-command-buffer copy
        if (!pack_and_stage_weights(model, use_fp8_)) { destroy(); return false; }

        // 4. Allocate resolution-dependent activation buffer & internal temporal images
        if (!ensure_resolution(rw, rh, ow, oh)) { destroy(); return false; }
        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw_ == rw && rh_ == rh && ow_ == ow && oh_ == oh && act_buf_.buf) return true;

        bool need_act_realloc  = (ow_ != ow || oh_ != oh || rw > max_rw_ || rh > max_rh_ || !act_buf_.buf);
        bool need_hist_realloc = (ow_ != ow || oh_ != oh || !tex_Hc_[0].img || need_act_realloc);
        bool need_ctap_realloc = use_ctap_tex_ && (rw_ != rw || rh_ != rh || !tex_ctap_.img);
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

            destroy_buffer(act_buf_);
            if (!create_device_buffer(act_buf_, cur,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
                return false;
            }
        }

        if (!sync_buf_.buf) {
            if (!create_device_buffer(sync_buf_, 256,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
                return false;
            }
        }

        if (need_ctap_realloc) {
            destroy_image(tex_ctap_);
            if (!create_storage_image(tex_ctap_, rw_, rh_, VK_FORMAT_R16G16B16A16_SFLOAT, smp_linear_)) return false;
            ctap_inited_ = false;
        }

        if (need_hist_realloc) {
            destroy_image(tex_Hc_[0]); destroy_image(tex_Hc_[1]);
            destroy_image(tex_Hh_[0]); destroy_image(tex_Hh_[1]);
            destroy_image(tex_L_[0]);  destroy_image(tex_L_[1]);

            if (!create_storage_image(tex_Hc_[0], W16_, H16_, VK_FORMAT_R16G16B16A16_SFLOAT, smp_linear_)) return false;
            if (!create_storage_image(tex_Hc_[1], W16_, H16_, VK_FORMAT_R16G16B16A16_SFLOAT, smp_linear_)) return false;
            if (!create_storage_image(tex_Hh_[0], Bw_,  Bh_,  VK_FORMAT_R16G16B16A16_SFLOAT, smp_linear_)) return false;
            if (!create_storage_image(tex_Hh_[1], Bw_,  Bh_,  VK_FORMAT_R16G16B16A16_SFLOAT, smp_linear_)) return false;
            if (use_fast_l_tex_) {
                if (!create_storage_image(tex_L_[0], 2 * W16_, 2 * H16_, VK_FORMAT_R16_SFLOAT, smp_linear_)) return false;
                if (!create_storage_image(tex_L_[1], 2 * W16_, 2 * H16_, VK_FORMAT_R16_SFLOAT, smp_linear_)) return false;
            } else if (use_l_quad_tex_) {
                if (!create_storage_image(tex_L_[0], W16_, H16_, VK_FORMAT_R32G32_UINT, smp_point_)) return false;
                if (!create_storage_image(tex_L_[1], W16_, H16_, VK_FORMAT_R32G32_UINT, smp_point_)) return false;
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
        VkCommandBuffer cmd,
        const NVSDK_NGX_ImageViewInfo_VK& col_info,
        const NVSDK_NGX_ImageViewInfo_VK& dep_info,
        const NVSDK_NGX_ImageViewInfo_VK& mv_info,
        const NVSDK_NGX_ImageViewInfo_VK& out_info,
        const NVSDK_NGX_ImageViewInfo_VK* exp_info,
        uint32_t col_bx, uint32_t col_by, uint32_t dep_bx, uint32_t dep_by,
        uint32_t mv_bx,  uint32_t mv_by,  uint32_t out_bx, uint32_t out_by,
        int rw, int rh, int ow, int oh, int mv_w, int mv_h,
        float jx, float jy, float mv_sx, float mv_sy, float pre_exp, float exp_scale,
        bool is_hdr, bool mv_low_res, bool mv_jittered, bool depth_inverted, bool auto_exposure, bool reset,
        VkQueryPool ts_pool = VK_NULL_HANDLE, uint32_t ts_base = 0)
    {
        if (!cmd || !col_info.ImageView || !dep_info.ImageView || !mv_info.ImageView || !out_info.ImageView) return false;
        if (col_info.Width == 0 || col_info.Height == 0 || dep_info.Width == 0 || dep_info.Height == 0 ||
            mv_info.Width == 0 || mv_info.Height == 0 || out_info.Width == 0 || out_info.Height == 0) return false;

        int out_fmt_kind = 0;
        bool out_is_srgb = false;
        if (!odd_vk::to_vk_uav_kind(out_info.Format, out_fmt_kind, out_is_srgb)) return false;

        if (!ensure_resolution(rw, rh, ow, oh)) return false;

        auto get_tex = [&](VkImageView iv, VkSampler smp) -> uint32_t {
            VkImageViewHandleInfoNVX hi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX };
            hi.imageView = iv;
            hi.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            hi.sampler = smp;
            return vk_.GetImageViewHandleNVX(dev_, &hi);
        };
        auto get_surf = [&](VkImageView iv) -> uint32_t {
            VkImageViewHandleInfoNVX hi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX };
            hi.imageView = iv;
            hi.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            hi.sampler = VK_NULL_HANDLE;
            return vk_.GetImageViewHandleNVX(dev_, &hi);
        };

        const uint32_t h_col = get_tex(col_info.ImageView, smp_point_);
        const uint32_t h_dep = get_tex(dep_info.ImageView, smp_point_);
        const uint32_t h_mv  = get_tex(mv_info.ImageView,  smp_point_);
        const uint32_t s_out = get_surf(out_info.ImageView);
        bool has_ext_exp = (!auto_exposure && exp_info && exp_info->ImageView);
        const uint32_t h_exp = has_ext_exp ? get_tex(exp_info->ImageView, smp_point_) : 0u;
        if (!h_col || !h_dep || !h_mv || !s_out) return false;

        const int cur_p = ping_;
        const int nxt_p = ping_ ^ 1;

        auto img_bar = [](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                          VkAccessFlags src_a, VkAccessFlags dst_a) {
            VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            b.srcAccessMask = src_a;
            b.dstAccessMask = dst_a;
            b.oldLayout = old_l;
            b.newLayout = new_l;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            return b;
        };
        auto compute_mem_bar = [&]() {
            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        auto launch = [&](VkCuFunctionNVX fn, uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t bx, uint32_t by, uint32_t bz, const void* arg_ptr) {
            const void* p_arr[1] = { arg_ptr };
            VkCuLaunchInfoNVX li{ VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX };
            li.function = fn;
            li.gridDimX = gx; li.gridDimY = gy; li.gridDimZ = gz;
            li.blockDimX = bx; li.blockDimY = by; li.blockDimZ = bz;
            li.sharedMemBytes = 0;
            li.paramCount = 1;
            li.pParams = p_arr;
            li.extraCount = 0;
            li.pExtras = nullptr;
            vk_.CmdCuLaunchKernelNVX(cmd, &li);
        };

        // Deferred Frame-0 weight upload inside game's command buffer (zero private queue!)
        if (!weights_uploaded_ && weights_upload_buf_.buf) {
            VkBufferCopy copy{ 0, 0, weights_blob_sz_ };
            vk_.CmdCopyBuffer(cmd, weights_upload_buf_.buf, weights_buf_.buf, 1, &copy);
            VkMemoryBarrier wb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            wb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            wb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &wb, 0, nullptr, 0, nullptr);
            weights_uploaded_ = true;
        } else if (weights_uploaded_ && weights_upload_buf_.buf && frame_idx_ >= 8) {
            destroy_buffer(weights_upload_buf_);
        }

        // Transition newly created internal images UNDEFINED -> GENERAL before first write
        if (needs_clear_) {
            VkImageMemoryBarrier init_b[7]{};
            uint32_t ni = 0;
            init_b[ni++] = img_bar(tex_Hc_[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            init_b[ni++] = img_bar(tex_Hc_[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            init_b[ni++] = img_bar(tex_Hh_[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            init_b[ni++] = img_bar(tex_Hh_[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            if (use_ctap_tex_ && !ctap_inited_) {
                init_b[ni++] = img_bar(tex_ctap_.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                ctap_inited_ = true;
            }
            if (use_fast_l_tex_ || use_l_quad_tex_) {
                init_b[ni++] = img_bar(tex_L_[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
                init_b[ni++] = img_bar(tex_L_[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 0, nullptr, 0, nullptr, ni, init_b);

            KClearArgs ca{};
            ca.d_exp_state = act_va(off_exp_state_);
            ca.d_xs        = act_va(off_xs_);
            ca.d_exp_sum   = act_va(off_exp_sum_);
            ca.d_exp_cnt   = act_va(off_exp_cnt_);
            ca.d_L0        = act_va(off_L_[0]);
            ca.d_L1        = act_va(off_L_[1]);
            ca.d_grid_sync = sync_buf_.bda;
            ca.s_Hc0 = tex_Hc_[0].s_surf; ca.s_Hc1 = tex_Hc_[1].s_surf;
            ca.s_Hh0 = tex_Hh_[0].s_surf; ca.s_Hh1 = tex_Hh_[1].s_surf;
            ca.s_L0  = (use_fast_l_tex_ || use_l_quad_tex_) ? tex_L_[0].s_surf : 0u;
            ca.s_L1  = (use_fast_l_tex_ || use_l_quad_tex_) ? tex_L_[1].s_surf : 0u;
            ca.W16 = W16_; ca.H16 = H16_; ca.Bw = Bw_; ca.Bh = Bh_;
            int mw = std::max(W16_, Bw_), mh = std::max(H16_, Bh_);
            launch(fn_clear_, uint32_t((mw + 15) / 16), uint32_t((mh + 15) / 16), 1, 16, 16, 1, &ca);

            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            VkImageMemoryBarrier cb[3]{};
            uint32_t ncb = 0;
            cb[ncb++] = img_bar(tex_Hc_[cur_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            cb[ncb++] = img_bar(tex_Hh_[cur_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            if (use_fast_l_tex_ || use_l_quad_tex_) {
                cb[ncb++] = img_bar(tex_L_[cur_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            }
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, ncb, cb);
            needs_clear_ = false;
        } else if (use_ctap_tex_ && !ctap_inited_) {
            VkImageMemoryBarrier cb = img_bar(tex_ctap_.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT);
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &cb);
            ctap_inited_ = true;
        }

        if (reset) frame_idx_ = 0;

        const float eff_pre_exp = (std::isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
        const float eff_exp_scale = (std::isfinite(exp_scale) && exp_scale > 0.0f) ? exp_scale : 1.0f;
        const float inv_col_w = 1.0f / float(col_info.Width), inv_col_h = 1.0f / float(col_info.Height);
        const float inv_dep_w = 1.0f / float(dep_info.Width), inv_dep_h = 1.0f / float(dep_info.Height);
        const float inv_mv_w  = 1.0f / float(mv_info.Width),  inv_mv_h  = 1.0f / float(mv_info.Height);
        const float mox = (mv_jittered && !reset) ? (jx - prev_jx_) : 0.0f;
        const float moy = (mv_jittered && !reset) ? (jy - prev_jy_) : 0.0f;
        const float s_fac = 0.5f;

        auto mark_ts = [&](uint32_t slot) {
            if (ts_pool && vk_.CmdWriteTimestamp) {
                vk_.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool, ts_base + slot);
            }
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
            uint32_t gx = (ea.use_auto_exp) ? 16u : 1u;
            launch(fn_expo_, gx, 1, 1, 256, 1, 1, &ea);
            compute_mem_bar();
        }
        mark_ts(1);

        const bool use_mv_dil = mv_low_res && (mv_info.Format == VK_FORMAT_R16G16_SFLOAT);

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
            ia.s_ctap = use_ctap_tex_ ? tex_ctap_.s_surf : 0u;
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
                launch(fn_out_color_, uint32_t((rw_ * rh_ + 255) / 256), 1, 1, 256, 1, 1, &ia);
                ia.d_ctap = 0;
                ia.s_ctap = 0;
                ia.d_mv_dil = 0;
            }
            uint32_t ntx = uint32_t((Bw_ + 7) / 8), nty = uint32_t((Bh_ + 7) / 8);
            bool use_in_hdr = (fused_color_ok && is_hdr && use_mv_dil && mv_bx == 0 && mv_by == 0);
            bool sm_t_fits = fast_mode_ || (float(rw_) <= 0.75f * float(ow_) && float(rh_) <= 0.75f * float(oh_));
            bool will_use_out_hdr_fast = (is_hdr && use_mv_dil && sm_t_fits &&
                                          (out_fmt_kind == 0 || (out_fmt_kind == 1 && (fast_mode_ ? fn_out_pix_hdr_r11_fast_ : fn_out_pix_hdr_r11_) != VK_NULL_HANDLE)));
            if (use_in_hdr && will_use_out_hdr_fast && use_ctap_tex_) {
                ia.d_ctapT = 0ull;
            }
            VkCuFunctionNVX fn_in = use_in_hdr
                ? ((fast_mode_ && fn_in_tiled_hdr_fast_) ? fn_in_tiled_hdr_fast_ : fn_in_tiled_hdr_)
                : fn_in_tiled_;
            launch(fn_in, ntx, nty, 1, 256, 1, 1, &ia);
            if (use_ctap_tex_) {
                VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                VkImageMemoryBarrier ib = img_bar(tex_ctap_.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       0, 1, &mb, 0, nullptr, 1, &ib);
            } else {
                compute_mem_bar();
            }
        }
        mark_ts(2);

        // 2..12. Eleven Fused Tensor Core Stages (e0..e4, m, d4..d0)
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
            } else {
                sa.x_skip   = act_va(off_S_[d.level]);
                if (d.head) {
                    sa.x_head   = act_va(off_head_pix_);
                    sa.s_Hh_out = tex_Hh_[nxt_p].s_surf;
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
            KStageArgs sa = fill_stage_args(i);
            if (stage_g_[i] > 1) {
                launch(fn_stage_[i], uint32_t((sa.nwx + stage_g_[i] - 1) / stage_g_[i]), uint32_t(sa.nwy), 1,
                       stage_bx_[i], 1, 1, &sa);
            } else if (fn_stage_w2_[i] && sa.nwx * sa.nwy <= 52) {
                launch(fn_stage_w2_[i], uint32_t(sa.nwx), uint32_t(sa.nwy), 1, 256, 1, 1, &sa);
            } else {
                launch(fn_stage_[i], uint32_t(sa.nwx), uint32_t(sa.nwy), 1, stage_bx_[i], 1, 1, &sa);
            }
            compute_mem_bar();
            mark_ts(uint32_t(3 + i));
        };

        if (fn_persist_mid_) {
            launch_single_stage(0); // e0
            launch_single_stage(1); // e1
            launch_single_stage(2); // e2
            launch_single_stage(3); // e3

            KPersistMidArgs pma{};
            pma.st[2] = fill_stage_args(4); // e4
            pma.st[3] = fill_stage_args(5); // m
            pma.st[4] = fill_stage_args(6); // d4
            const int max_nwin = std::max(pma.st[2].nwx * pma.st[2].nwy, pma.st[4].nwx * pma.st[4].nwy);
            if (max_nwin <= persist_ctas_) {
                const uint32_t ncta = uint32_t(std::max(1, max_nwin));
                pma.d_grid_sync = sync_buf_.bda;
                pma.sync_base   = persist_sync_gen_;
                pma.run_e2_d2   = 0;
                persist_sync_gen_ += 2u * ncta;

                mark_ts(uint32_t(3 + 4));
                mark_ts(uint32_t(3 + 5));
                launch(fn_persist_mid_, ncta, 1, 1, 256, 1, 1, &pma);
                compute_mem_bar();
                mark_ts(uint32_t(3 + 6));
            } else {
                launch_single_stage(4);
                launch_single_stage(5);
                launch_single_stage(6);
            }

            launch_single_stage(7);  // d3
            launch_single_stage(8);  // d2
            launch_single_stage(9);  // d1
            launch_single_stage(10); // d0
        } else {
            for (int i = 0; i < 11; ++i) launch_single_stage(i);
        }

        // 13. Output Reconstruction Stage (bpk_out_pixel_c -> Game Output Storage Image + Hc_out + L_out)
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
            oa.h_Hc = tex_Hc_[cur_p].h_tex; oa.s_Hc_out = tex_Hc_[nxt_p].s_surf;
            oa.h_L_in  = (use_fast_l_tex_ || use_l_quad_tex_) ? tex_L_[cur_p].h_tex  : 0u;
            oa.s_L_out = (use_fast_l_tex_ || use_l_quad_tex_) ? tex_L_[nxt_p].s_surf : 0u;
            oa.h_ctap  = use_ctap_tex_ ? tex_ctap_.h_tex : 0u;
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

            uint32_t gx = uint32_t((W16_ / 16) * (H16_ / 8));
            bool sm_t_fits = fast_mode_ || (float(rw_) <= 0.75f * float(ow_) && float(rh_) <= 0.75f * float(oh_));
            VkCuFunctionNVX fn_out = (fast_mode_ && fn_out_pix_fast_) ? fn_out_pix_fast_ : fn_out_pix_;
            if (is_hdr && use_mv_dil && !oa.encode_srgb && sm_t_fits) {
                if (out_fmt_kind == 0) {
                    fn_out = (fast_mode_ && fn_out_pix_hdr_f16_fast_) ? fn_out_pix_hdr_f16_fast_ : fn_out_pix_hdr_f16_;
                } else if (out_fmt_kind == 1) {
                    if (fast_mode_ && fn_out_pix_hdr_r11_fast_) fn_out = fn_out_pix_hdr_r11_fast_;
                    else if (!fast_mode_ && fn_out_pix_hdr_r11_) fn_out = fn_out_pix_hdr_r11_;
                }
            }
            launch(fn_out, gx, 1, 1, 128, 1, 1, &oa);
        }

        // Flip ping-pong temporal image layouts + make r_out writes visible to subsequent game passes
        {
            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;

            VkImageMemoryBarrier sb[7]{};
            uint32_t nsb = 0;
            sb[nsb++] = img_bar(tex_Hc_[cur_p].img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            sb[nsb++] = img_bar(tex_Hc_[nxt_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            sb[nsb++] = img_bar(tex_Hh_[cur_p].img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            sb[nsb++] = img_bar(tex_Hh_[nxt_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            if (use_ctap_tex_) {
                sb[nsb++] = img_bar(tex_ctap_.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }
            if (use_fast_l_tex_ || use_l_quad_tex_) {
                sb[nsb++] = img_bar(tex_L_[cur_p].img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                sb[nsb++] = img_bar(tex_L_[nxt_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            }
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1, &mb, 0, nullptr, nsb, sb);
        }
        mark_ts(14);

        ping_ = nxt_p;
        first_frame_ = false;
        frame_idx_++;
        prev_jx_ = jx; prev_jy_ = jy;
        return true;
    }

    void destroy() {
        if (dev_) {
            auto kill_fn = [&](VkCuFunctionNVX& f) {
                if (f && vk_.DestroyCuFunctionNVX) { vk_.DestroyCuFunctionNVX(dev_, f, nullptr); f = VK_NULL_HANDLE; }
            };
            kill_fn(fn_clear_); kill_fn(fn_expo_); kill_fn(fn_out_color_);
            kill_fn(fn_in_tiled_); kill_fn(fn_in_tiled_hdr_); kill_fn(fn_in_tiled_hdr_fast_);
            kill_fn(fn_out_pix_); kill_fn(fn_out_pix_hdr_f16_); kill_fn(fn_out_pix_hdr_r11_);
            kill_fn(fn_out_pix_fast_); kill_fn(fn_out_pix_hdr_f16_fast_); kill_fn(fn_out_pix_hdr_r11_fast_);
            kill_fn(fn_persist_mid_);
            for (int i = 0; i < 11; ++i) { kill_fn(fn_stage_[i]); kill_fn(fn_stage_w2_[i]); }
            if (cu_mod_ && vk_.DestroyCuModuleNVX) { vk_.DestroyCuModuleNVX(dev_, cu_mod_, nullptr); cu_mod_ = VK_NULL_HANDLE; }

            destroy_image(tex_Hc_[0]); destroy_image(tex_Hc_[1]);
            destroy_image(tex_Hh_[0]); destroy_image(tex_Hh_[1]);
            destroy_image(tex_L_[0]);  destroy_image(tex_L_[1]);
            destroy_image(tex_ctap_);

            destroy_buffer(act_buf_);
            destroy_buffer(sync_buf_);
            destroy_buffer(weights_buf_);
            destroy_buffer(weights_upload_buf_);

            if (smp_linear_ && vk_.DestroySampler) { vk_.DestroySampler(dev_, smp_linear_, nullptr); smp_linear_ = VK_NULL_HANDLE; }
            if (smp_point_  && vk_.DestroySampler) { vk_.DestroySampler(dev_, smp_point_,  nullptr); smp_point_  = VK_NULL_HANDLE; }
        }
        weights_blob_sz_ = 0;
        weights_uploaded_ = false;
        ctap_inited_ = false;
        inst_ = VK_NULL_HANDLE; pd_ = VK_NULL_HANDLE; dev_ = VK_NULL_HANDLE;
        rw_ = rh_ = max_rw_ = max_rh_ = ow_ = oh_ = 0;
    }

private:
    struct GpuBuffer {
        VkBuffer        buf = VK_NULL_HANDLE;
        VkDeviceMemory  mem = VK_NULL_HANDLE;
        VkDeviceAddress bda = 0;
    };
    struct GpuImage {
        VkImage        img    = VK_NULL_HANDLE;
        VkDeviceMemory mem    = VK_NULL_HANDLE;
        VkImageView    view   = VK_NULL_HANDLE;
        uint32_t       h_tex  = 0;
        uint32_t       s_surf = 0;
    };

    odd_vk::VkFuncs vk_{};
    VkInstance       inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice pd_   = VK_NULL_HANDLE;
    VkDevice         dev_  = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    int rw_ = 0, rh_ = 0, max_rw_ = 0, max_rh_ = 0, ow_ = 0, oh_ = 0, W16_ = 0, H16_ = 0, Bw_ = 0, Bh_ = 0;
    int ping_ = 0, frame_idx_ = 0;
    uint32_t persist_sync_gen_ = 0;
    int persist_ctas_ = 16;
    bool needs_clear_ = true, first_frame_ = true, ctap_inited_ = false;
    bool use_fp8_ = true, fast_mode_ = false, use_ctap_tex_ = true;
    bool use_fast_l_tex_ = false, use_l_quad_tex_ = false, apply_fp8_heuristics_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    VkCuModuleNVX   cu_mod_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_clear_ = VK_NULL_HANDLE, fn_expo_ = VK_NULL_HANDLE, fn_out_color_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_in_tiled_ = VK_NULL_HANDLE, fn_in_tiled_hdr_ = VK_NULL_HANDLE, fn_in_tiled_hdr_fast_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_out_pix_ = VK_NULL_HANDLE, fn_out_pix_hdr_f16_ = VK_NULL_HANDLE, fn_out_pix_hdr_r11_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_out_pix_fast_ = VK_NULL_HANDLE, fn_out_pix_hdr_f16_fast_ = VK_NULL_HANDLE, fn_out_pix_hdr_r11_fast_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_persist_mid_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_stage_[11]{};
    VkCuFunctionNVX fn_stage_w2_[11]{};
    int      stage_g_[11]{};
    uint32_t stage_bx_[11]{};

    GpuBuffer weights_buf_, weights_upload_buf_;
    size_t weights_blob_sz_ = 0;
    bool weights_uploaded_ = false;
    KPackedWeightLayout wl_{};

    GpuBuffer act_buf_, sync_buf_;
    uint64_t off_exp_state_ = 0, off_xs_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0;
    uint64_t off_ctap_ = 0, off_ctapT_ = 0, off_mv_dil_ = 0, off_L_[2]{}, off_X0_ = 0;
    uint64_t off_S_[5]{}, off_A_ = 0, off_B_ = 0, off_head_pix_ = 0;

    GpuImage tex_Hc_[2], tex_Hh_[2], tex_L_[2], tex_ctap_;
    VkSampler smp_linear_ = VK_NULL_HANDLE, smp_point_ = VK_NULL_HANDLE;

    uint64_t wva(uint64_t off)   const { return weights_buf_.bda + off; }
    uint64_t act_va(uint64_t off) const { return act_buf_.bda + off; }

    bool create_buffer(GpuBuffer& out, size_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, bool need_bda) {
        VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bci.size = VkDeviceSize(size);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.CreateBuffer(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vk_.GetBufferMemoryRequirements(dev_, out.buf, &mr);
        uint32_t mt = odd_vk::find_memory_type(mem_props_, mr.memoryTypeBits, mem_flags);
        if (mt == ~0u) mt = odd_vk::find_memory_type(mem_props_, mr.memoryTypeBits, 0);
        if (mt == ~0u) { destroy_buffer(out); return false; }

        VkMemoryAllocateFlagsInfo mafi{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.pNext = need_bda ? &mafi : nullptr;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vk_.AllocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) { destroy_buffer(out); return false; }
        if (vk_.BindBufferMemory(dev_, out.buf, out.mem, 0) != VK_SUCCESS) { destroy_buffer(out); return false; }

        if (need_bda) {
            VkBufferDeviceAddressInfo bdai{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
            bdai.buffer = out.buf;
            out.bda = vk_.GetBufferDeviceAddress(dev_, &bdai);
            if (!out.bda) { destroy_buffer(out); return false; }
        }
        return true;
    }

    bool create_device_buffer(GpuBuffer& out, size_t size, VkBufferUsageFlags usage) {
        return create_buffer(out, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }

    void destroy_buffer(GpuBuffer& b) {
        if (dev_) {
            if (b.buf && vk_.DestroyBuffer) { vk_.DestroyBuffer(dev_, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
            if (b.mem && vk_.FreeMemory)    { vk_.FreeMemory(dev_, b.mem, nullptr);    b.mem = VK_NULL_HANDLE; }
        }
        b.bda = 0;
    }

    bool create_storage_image(GpuImage& out, int w, int h, VkFormat fmt, VkSampler smp) {
        VkImageCreateInfo ici{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = { uint32_t(w), uint32_t(h), 1u };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vk_.CreateImage(dev_, &ici, nullptr, &out.img) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vk_.GetImageMemoryRequirements(dev_, out.img, &mr);
        uint32_t mt = odd_vk::find_memory_type(mem_props_, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == ~0u) { destroy_image(out); return false; }

        VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vk_.AllocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) { destroy_image(out); return false; }
        if (vk_.BindImageMemory(dev_, out.img, out.mem, 0) != VK_SUCCESS) { destroy_image(out); return false; }

        VkImageViewCreateInfo ivci{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        ivci.image = out.img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (vk_.CreateImageView(dev_, &ivci, nullptr, &out.view) != VK_SUCCESS) { destroy_image(out); return false; }

        VkImageViewHandleInfoNVX hi_tex{ VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX };
        hi_tex.imageView = out.view;
        hi_tex.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        hi_tex.sampler = smp;
        out.h_tex = vk_.GetImageViewHandleNVX(dev_, &hi_tex);

        VkImageViewHandleInfoNVX hi_surf{ VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX };
        hi_surf.imageView = out.view;
        hi_surf.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        hi_surf.sampler = VK_NULL_HANDLE;
        out.s_surf = vk_.GetImageViewHandleNVX(dev_, &hi_surf);
        return (out.h_tex != 0 && out.s_surf != 0);
    }

    void destroy_image(GpuImage& im) {
        if (dev_) {
            if (im.view && vk_.DestroyImageView) { vk_.DestroyImageView(dev_, im.view, nullptr); im.view = VK_NULL_HANDLE; }
            if (im.img  && vk_.DestroyImage)     { vk_.DestroyImage(dev_, im.img, nullptr);      im.img  = VK_NULL_HANDLE; }
            if (im.mem  && vk_.FreeMemory)       { vk_.FreeMemory(dev_, im.mem, nullptr);        im.mem  = VK_NULL_HANDLE; }
        }
        im.h_tex = 0; im.s_surf = 0;
    }

    bool pack_and_stage_weights(const ModelK& m, bool use_fp8) {
        std::vector<uint8_t> blob;
        pack_model_k_blob(m, blob, wl_, use_fp8, apply_fp8_heuristics_);
        size_t blob_sz = blob.size();

        if (!create_device_buffer(weights_buf_, blob_sz,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
            return false;
        }
        if (!create_buffer(weights_upload_buf_, blob_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false)) {
            return false;
        }
        void* p_up = nullptr;
        if (vk_.MapMemory(dev_, weights_upload_buf_.mem, 0, VkDeviceSize(blob_sz), 0, &p_up) != VK_SUCCESS || !p_up) {
            return false;
        }
        std::memcpy(p_up, blob.data(), blob_sz);
        vk_.UnmapMemory(dev_, weights_upload_buf_.mem);
        weights_blob_sz_ = blob_sz;
        weights_uploaded_ = false;
        return true;
    }
};

} // namespace bpk
