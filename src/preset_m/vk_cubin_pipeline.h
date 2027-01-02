#pragma once
// Pure Vulkan + VK_NVX_binary_import / VK_NVX_image_view_handle Native CUBIN Pipeline
// for Blackwell SM 12.0 & Ada SM 8.9 Preset M v1.6.1 (reuses the exact embedded CUBINs).
// Dispatches all Preset M kernels directly onto the game's VkCommandBuffer with
// zero CopyIn, zero CopyOut, zero private VkQueue, and zero Vulkan SDK dependency.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>

#include "../vk_minimal.h"
#include "cubin_args.h"
#include "nvapi_weights_pack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpm {

#ifndef BPM_V13B_SKIP_MASK
#define BPM_V13B_SKIP_MASK 0
#endif

class VkCubinPipeline {
public:
    static constexpr int kNumTimestamps = 17; // 0..16

    ~VkCubinPipeline() { destroy(); }

    bool init(VkInstance inst, VkPhysicalDevice pd, VkDevice dev,
              PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
              const ModelM& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size)
    {
        destroy();
        if (!inst || !pd || !dev || !cubin_data || cubin_size == 0) return false;
        if (!vk_.load(inst, dev, gipa, gdpa)) return false;

        inst_ = inst;
        pd_   = pd;
        dev_  = dev;
        vk_.GetPhysicalDeviceMemoryProperties(pd_, &mem_props_);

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
        const KernelSpec specs[] = {
            { &fn_clear_,                 "bpm_clear_temporal" },
            { &fn_exp_fused_hdr_,         "bpm_exposure_fused_hdr" },
            { &fn_exp_fused_sdr_,         "bpm_exposure_fused_sdr" },
            { &fn_exp_finish_,            "bpm_exposure_finish" },
            { &fn_enc0_hdr_,              "bpm_enc0_fused_hdr" },
            { &fn_enc0_sdr_,              "bpm_enc0_fused" },
            { &fn_swin_c64_,              "bpm_swin_c64" },
            { &fn_merge1_enc2_u4_,        "bpm_merge1_enc2_u4" },
            { &fn_merge2_b0_u4_,          "bpm_merge2_b0_u4" },
            { &fn_merge2_b0_wpw1_u4_,     "bpm_merge2_b0_wpw1_u4" },
            { &fn_swin_c128_u4_,          "bpm_swin_c128_u4" },
            { &fn_swin_c128_wpw1_u4_,     "bpm_swin_c128_wpw1_u4" },
            { &fn_swin_b1_b4_persist_,    "bpm_swin_b1_b4_persist" },
            { &fn_exp_128_96_u4_,         "bpm_swin_expand_128_96_u4" },
            { &fn_exp_128_96_wpw1_u4_,    "bpm_swin_expand_128_96_wpw1_u4" },
            { &fn_exp_96_64_u4_,          "bpm_swin_expand_96_64_u4" },
            { &fn_dec1_dec0_hdr_,         "bpm_dec1_dec0_hdr" },
            { &fn_dec1_dec0_sdr_,         "bpm_dec1_dec0_fused" },
            { &fn_post_recon_hdr_,        "bpm_post_recon_hdr" },
            { &fn_post_recon_sdr_,        "bpm_post_recon" },
            { &fn_output_filter_hdr_f16_, "bpm_output_filter_hdr_f16" },
            { &fn_output_filter_hdr_r11_, "bpm_output_filter_hdr_r11" },
            { &fn_output_filter_gen_,     "bpm_output_filter" },
        };
        for (const auto& sp : specs) {
            if (!load_fn(*sp.dst, sp.name)) { destroy(); return false; }
        }

        // 2. Samplers (linear clamp for internal histories, point clamp for game inputs)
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

        // 3. Pack & stage all ModelM weights for Frame-0 in-command-buffer copy
        if (!pack_and_stage_weights(model)) { destroy(); return false; }

        // 4. Allocate resolution-dependent activation buffer & 7 temporal textures
        if (!ensure_resolution(rw, rh, ow, oh)) { destroy(); return false; }
        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw_ == rw && rh_ == rh && ow_ == ow && oh_ == oh && act_buf_.buf) return true;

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
        alloc_off(off_exp_,        8);
        alloc_off(off_exp_sum_,    4);
        alloc_off(off_exp_cnt_,    4);
        alloc_off(off_bsync_,      256);

        // Identical non-overlapping activation aliasing as D3D12 v1.2 (~45% VRAM savings!)
        const size_t swin_base = cur;
        alloc_off(off_enc0_,  size_t(H)  * W  * 64);
        off_e1_ = off_enc0_;
        alloc_off(off_skip1_, size_t(H)  * W  * 64);
        const size_t post_rf0_base = cur;
        alloc_off(off_skip2_, size_t(H2) * W2 * 96);
        alloc_off(off_b0_,    size_t(H4) * W4 * 128);
        alloc_off(off_b1_,    size_t(H4) * W4 * 128);
        alloc_off(off_e2_,    size_t(H2) * W2 * 96);
        const size_t swin_end = cur;

        off_rf0_ = post_rf0_base;
        const size_t rf0_end = post_rf0_base + align256(rpx * 16);

        const size_t disp_sz = align256(size_t(dw_) * dh_ * 4);
        if (swin_base + disp_sz <= post_rf0_base) {
            off_disp_4b_ = swin_base;
            cur = std::max(swin_end, rf0_end);
        } else {
            off_disp_4b_ = rf0_end;
            cur = std::max(swin_end, rf0_end + disp_sz);
        }

        destroy_buffer(act_buf_);
        if (!create_device_buffer(act_buf_, cur,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
            return false;
        }

        destroy_image(tex_hist_[0]);   destroy_image(tex_hist_[1]);   destroy_image(tex_reduced_);
        destroy_image(tex_mhist_[0]);  destroy_image(tex_mhist_[1]);
        destroy_image(tex_latent_[0]); destroy_image(tex_latent_[1]);

        if (!create_storage_image(tex_hist_[0],   dw_,      dh_,      VK_FORMAT_A2B10G10R10_UNORM_PACK32, smp_linear_)) return false;
        if (!create_storage_image(tex_hist_[1],   dw_,      dh_,      VK_FORMAT_A2B10G10R10_UNORM_PACK32, smp_linear_)) return false;
        if (!create_storage_image(tex_reduced_,   dw_ >> 1, dh_ >> 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, smp_linear_)) return false;
        if (!create_storage_image(tex_mhist_[0],  rw_,      rh_,      VK_FORMAT_R16G16_SFLOAT,            smp_linear_)) return false;
        if (!create_storage_image(tex_mhist_[1],  rw_,      rh_,      VK_FORMAT_R16G16_SFLOAT,            smp_linear_)) return false;
        if (!create_storage_image(tex_latent_[0], rw_,      rh_,      VK_FORMAT_R8G8B8A8_SNORM,           smp_linear_)) return false;
        if (!create_storage_image(tex_latent_[1], rw_,      rh_,      VK_FORMAT_R8G8B8A8_SNORM,           smp_linear_)) return false;

        ping_ = 0;
        needs_clear_ = true;
        frame_idx_ = 0;
        prev_jx_ = 0.0f;
        prev_jy_ = 0.0f;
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

        // Deferred Frame-0 weight upload inside game's command buffer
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

        if (needs_clear_) {
            VkImageMemoryBarrier init_b[7] = {
                img_bar(tex_hist_[0].img,   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_hist_[1].img,   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_reduced_.img,   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_mhist_[0].img,  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_mhist_[1].img,  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_latent_[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_latent_[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT),
            };
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 0, nullptr, 0, nullptr, 7, init_b);

            CubinClearTemporalArgs ca{};
            ca.d_exp     = act_va(off_exp_);
            ca.d_exp_sum = act_va(off_exp_sum_);
            ca.d_exp_cnt = act_va(off_exp_cnt_);
            ca.d_bsync   = act_va(off_bsync_);
            ca.s_hist0   = tex_hist_[0].s_surf;
            ca.s_hist1   = tex_hist_[1].s_surf;
            ca.s_reduced = tex_reduced_.s_surf;
            ca.s_mhist0  = tex_mhist_[0].s_surf;
            ca.s_mhist1  = tex_mhist_[1].s_surf;
            ca.s_latent0 = tex_latent_[0].s_surf;
            ca.s_latent1 = tex_latent_[1].s_surf;
            ca.dw = dw_; ca.dh = dh_; ca.rw = rw_; ca.rh = rh_;
            int mw = std::max(dw_, rw_), mh = std::max(dh_, rh_);
            launch(fn_clear_, uint32_t((mw + 15) / 16), uint32_t((mh + 15) / 16), 1, 16, 16, 1, &ca);

            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            VkImageMemoryBarrier cb[4] = {
                img_bar(tex_hist_[cur_p].img,   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
                img_bar(tex_reduced_.img,       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
                img_bar(tex_mhist_[cur_p].img,  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
                img_bar(tex_latent_[cur_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
            };
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 4, cb);
            needs_clear_ = false;
        }

        const int decode_srgb = (!is_hdr && !odd_vk::is_srgb_vk(col_info.Format)) ? 1 : 0;
        const int encode_srgb = (!is_hdr || out_is_srgb) ? 1 : 0;
        const float inv_pre_exp = 1.0f / pre_exp;
        const float inv_col_w = 1.0f / float(col_info.Width), inv_col_h = 1.0f / float(col_info.Height);
        const float inv_dep_w = 1.0f / float(dep_info.Width), inv_dep_h = 1.0f / float(dep_info.Height);
        const float inv_mv_w  = 1.0f / float(mv_info.Width),  inv_mv_h  = 1.0f / float(mv_info.Height);
        const float inv_dw = 1.0f / float(dw_), inv_dh = 1.0f / float(dh_);
        const float inv_rw = 1.0f / float(rw_), inv_rh = 1.0f / float(rh_);

        const float eff_mv_sx = mv_sx * (mv_low_res ? 1.0f : (float(rw_) / float(mv_w)));
        const float eff_mv_sy = mv_sy * (mv_low_res ? 1.0f : (float(rh_) / float(mv_h)));
        const float jpx = reset ? 0.0f : prev_jx_;
        const float jpy = reset ? 0.0f : prev_jy_;
        const float jit_dx = (mv_jittered && !reset) ? (jx - prev_jx_) : 0.0f;
        const float jit_dy = (mv_jittered && !reset) ? (jy - prev_jy_) : 0.0f;

        auto mark_ts = [&](uint32_t slot) {
            if (ts_pool && vk_.CmdWriteTimestamp) {
                vk_.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ts_pool, ts_base + slot);
            }
        };

        // 0. Exposure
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
            launch(decode_srgb ? fn_exp_fused_sdr_ : fn_exp_fused_hdr_, 16, 1, 1, 256, 1, 1, &ea);
            compute_mem_bar();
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
            launch(fn_exp_finish_, 1, 1, 1, 1, 1, 1, &fa);
            compute_mem_bar();
        }
        mark_ts(1);

        const int H = fh_ / 2, W = fw_ / 2;
        const int H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
        const int parity = frame_idx_ & 1;

        // 1. enc0_fused (hide tex_reduced_ SHADER_READ_ONLY -> GENERAL behind Swin)
        {
            CubinEnc0Args ea{};
            ea.d_motion_col = act_va(off_motion_col_);
            ea.d_exp = act_va(off_exp_); ea.d_enc0 = act_va(off_enc0_);
            ea.d_W = wva(w_enc0_W_); ea.d_b_h2 = wva(w_enc0_b_h2_); ea.d_T_tab = wva(w_enc0_T_);
            ea.h_col = h_col; ea.h_dep = h_dep; ea.h_mv = h_mv;
            ea.h_reduced = tex_reduced_.h_tex;
            ea.h_mhist_prev = tex_mhist_[cur_p].h_tex;
            ea.h_latent_prev = tex_latent_[cur_p].h_tex;
            ea.s_mhist_out = tex_mhist_[nxt_p].s_surf;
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
            uint32_t ntx = uint32_t((W + 3) / 4), nty = uint32_t((H + 3) / 4);
            launch(decode_srgb ? fn_enc0_sdr_ : fn_enc0_hdr_, uint32_t((ntx * nty + 3u) / 4u), 1, 1, 128, 1, 1, &ea);

            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            VkImageMemoryBarrier eb = img_bar(tex_reduced_.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                              VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 1, &eb);
            mark_ts(2);
        }

        // 2. 10-Stage Swin U-Net
        auto o = [&](const char* nm) { return window_offset_m(nm, parity); };
        auto fill_swin = [&](auto& dst, const SwinOffsets& s) {
            dst.gamma1_h2 = wva(s.gamma1_h2); dst.gamma2_h2 = wva(s.gamma2_h2);
            dst.B_h2      = wva(s.B_h2);      dst.bp_h2     = wva(s.bp_h2);
            dst.b1_h2     = wva(s.b1_h2);     dst.b2_h2     = wva(s.b2_h2);
        };

        // enc1 -> merge1+enc2
        {
            auto [ox, oy] = o("enc1");
            CubinSwinBlockArgs sa{};
            sa.x_in = act_va(off_enc0_); sa.skip_in = 0; sa.x_out = act_va(off_skip1_);
            sa.H = H; sa.W = W; sa.ox = ox; sa.oy = oy;
            sa.nwx = (W + ox + 3) / 4; sa.nwy = (H + oy + 3) / 4;
            fill_swin(sa, swin_[0]);
            sa.Wqk_u4 = wva(swin_[0].Wqk_u4); sa.Wv_u4 = wva(swin_[0].Wv_u4); sa.Wp_u4 = wva(swin_[0].Wp_u4);
            sa.W1_u4  = wva(swin_[0].W1_u4);  sa.W2_u4 = wva(swin_[0].W2_u4);
            launch(fn_swin_c64_, uint32_t((sa.nwx * sa.nwy + 1) / 2), 1, 1, 32, 1, 1, &sa);
            compute_mem_bar();
            mark_ts(3);
            mark_ts(4);

            auto [ox2, oy2] = o("enc2");
            CubinMergeSwinArgs ma{};
            ma.s_in = act_va(off_skip1_); ma.x_out = act_va(off_skip2_);
            ma.H_in = H; ma.W_in = W; ma.H = H2; ma.W = W2; ma.ox = ox2; ma.oy = oy2;
            ma.nwx = (W2 + ox2 + 3) / 4; ma.nwy = (H2 + oy2 + 3) / 4;
            ma.Wm = wva(swin_[0].Wm); ma.bm_h2 = wva(swin_[0].bm_h2);
            fill_swin(ma, swin_[1]);
            ma.Wqk_u4 = wva(swin_[1].Wqk_u4); ma.Wv_u4 = wva(swin_[1].Wv_u4); ma.Wp_u4 = wva(swin_[1].Wp_u4);
            ma.W1_u4  = wva(swin_[1].W1_u4);  ma.W2_u4 = wva(swin_[1].W2_u4);
            launch(fn_merge1_enc2_u4_, uint32_t((ma.nwx * ma.nwy + 1) / 2), 1, 1, 32, 1, 1, &ma);
            compute_mem_bar();
            mark_ts(5);
        }

        // merge2+b0
        {
            mark_ts(6);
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
                launch(fn_merge2_b0_wpw1_u4_, uint32_t(b0_wins), 1, 1, 32, 1, 1, &ma);
            } else {
                launch(fn_merge2_b0_u4_, uint32_t((b0_wins + 1) / 2), 1, 1, 32, 1, 1, &ma);
            }
            compute_mem_bar();
            mark_ts(7);
        }

        // b1..b4
        uint64_t cur_va = act_va(off_b1_), nxt_va = act_va(off_b0_);
        const char* bnames[6] = {"b0", "b1", "b2", "b3", "b4", "b5"};
        for (int i = 1; i < 5; ++i) {
            if ((BPM_V13B_SKIP_MASK & (1 << i)) != 0) {
                mark_ts(uint32_t(7 + i));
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
                launch(fn_swin_c128_wpw1_u4_, uint32_t(bi_wins), 1, 1, 32, 1, 1, &ba);
            } else {
                launch(fn_swin_c128_u4_, uint32_t((bi_wins + 1) / 2), 1, 1, 32, 1, 1, &ba);
            }
            compute_mem_bar();
            mark_ts(uint32_t(7 + i));
            std::swap(cur_va, nxt_va);
        }

        // b5 + expand2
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
                launch(fn_exp_128_96_wpw1_u4_, uint32_t(b5_wins), 1, 1, 32, 1, 1, &ea);
            } else {
                launch(fn_exp_128_96_u4_, uint32_t((b5_wins + 1) / 2), 1, 1, 32, 1, 1, &ea);
            }
            compute_mem_bar();
            mark_ts(12);
        }

        // dec2 + expand1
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
            launch(fn_exp_96_64_u4_, uint32_t((ea.nwx * ea.nwy + 1) / 2), 1, 1, 32, 1, 1, &ea);
            compute_mem_bar();
            mark_ts(13);
        }

        // 3. dec1 + dec0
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
            da.h_col = h_col; da.h_latent_prev = tex_latent_[cur_p].h_tex; da.s_latent_out = tex_latent_[nxt_p].s_surf;
            da.H = H; da.W = W; da.ox = oxd1; da.oy = oyd1;
            da.nwx = (W + oxd1 + 3) / 4; da.nwy = (H + oyd1 + 3) / 4;
            da.rw = rw_; da.rh = rh_; da.dw = dw_; da.dh = dh_;
            da.col_bx = col_bx; da.col_by = col_by;
            da.inv_col_w = inv_col_w; da.inv_col_h = inv_col_h;
            da.inv_rw = inv_rw; da.inv_rh = inv_rh;
            da.jx = jx; da.jy = jy; da.jpx = jpx; da.jpy = jpy;
            da.inv_pre_exp = inv_pre_exp;
            da.reset = reset ? 1 : 0; da.decode_srgb = decode_srgb;
            launch(decode_srgb ? fn_dec1_dec0_sdr_ : fn_dec1_dec0_hdr_, uint32_t((da.nwx * da.nwy + 1) / 2), 1, 1, 32, 1, 1, &da);
            compute_mem_bar();
            mark_ts(14);
        }

        // 4. Post Reconstruction
        {
            CubinPostReconArgs pa{};
            pa.in_rf0 = act_va(off_rf0_);
            pa.d_motion_col = act_va(off_motion_col_);
            pa.disp_out_4b = act_va(off_disp_4b_); pa.d_exp = act_va(off_exp_);
            pa.h_col = h_col; pa.h_hist_prev = tex_hist_[cur_p].h_tex;
            pa.s_hist_out = tex_hist_[nxt_p].s_surf; pa.s_reduced_out = tex_reduced_.s_surf;
            pa.rw = rw_; pa.rh = rh_; pa.dw = dw_; pa.dh = dh_;
            pa.col_bx = col_bx; pa.col_by = col_by;
            pa.inv_col_w = inv_col_w; pa.inv_col_h = inv_col_h;
            pa.inv_dw = inv_dw; pa.inv_dh = inv_dh;
            pa.rx = float(rw_) / float(dw_); pa.ry = float(rh_) / float(dh_);
            pa.jx = jx; pa.jy = jy; pa.s_param = post_s_; pa.inv_pre_exp = inv_pre_exp;
            pa.reset = reset ? 1 : 0; pa.decode_srgb = decode_srgb;
            launch(decode_srgb ? fn_post_recon_sdr_ : fn_post_recon_hdr_,
                   uint32_t((dw_ + 31) / 32), uint32_t((dh_ + 15) / 16), 1, 32, 8, 1, &pa);

            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            VkImageMemoryBarrier pb = img_bar(tex_hist_[nxt_p].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 1, &mb, 0, nullptr, 1, &pb);
            mark_ts(15);
        }

        // 5. Output Filter -> Direct Vulkan Output Storage Image!
        {
            CubinOutputFilterArgs oa{};
            oa.disp_4b = act_va(off_disp_4b_); oa.d_exp = act_va(off_exp_);
            oa.s_out = s_out; oa.out_bx = out_bx; oa.out_by = out_by; oa.out_fmt_kind = out_fmt_kind;
            oa.dw = dw_; oa.dh = dh_; oa.ow = ow_; oa.oh = oh_;
            oa.pre_exp = pre_exp; oa.encode_srgb = encode_srgb;
            oa.h_hist_out = tex_hist_[nxt_p].h_tex; oa.pad0 = 0;
            for (int i = 0; i < 5; ++i) {
                oa.w_even[i] = fwt_.w_even[i];
                oa.w_odd[i]  = fwt_.w_odd[i];
            }
            VkCuFunctionNVX fn_out = fn_output_filter_gen_;
            if (!encode_srgb) {
                if (out_fmt_kind == 0) fn_out = fn_output_filter_hdr_f16_;
                else if (out_fmt_kind == 1) fn_out = fn_output_filter_hdr_r11_;
            }
            launch(fn_out, uint32_t((ow_ + 31) / 32), uint32_t((oh_ + 15) / 16), 1, 32, 8, 1, &oa);
        }

        // Swap temporal texture layouts + flush r_out writes to subsequent game passes
        {
            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;

            VkImageMemoryBarrier sb[6] = {
                img_bar(tex_reduced_.img,       VK_IMAGE_LAYOUT_GENERAL,                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
                img_bar(tex_hist_[cur_p].img,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,                  VK_ACCESS_SHADER_READ_BIT,  VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_mhist_[cur_p].img,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,                  VK_ACCESS_SHADER_READ_BIT,  VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_latent_[cur_p].img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,                  VK_ACCESS_SHADER_READ_BIT,  VK_ACCESS_SHADER_WRITE_BIT),
                img_bar(tex_mhist_[nxt_p].img,  VK_IMAGE_LAYOUT_GENERAL,                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
                img_bar(tex_latent_[nxt_p].img, VK_IMAGE_LAYOUT_GENERAL,                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
            };
            vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1, &mb, 0, nullptr, 6, sb);
            mark_ts(16);
        }

        ping_ = nxt_p;
        prev_jx_ = jx;
        prev_jy_ = jy;
        frame_idx_++;
        return true;
    }

    void destroy() {
        if (dev_) {
            VkCuFunctionNVX* fns[] = {
                &fn_clear_, &fn_exp_fused_hdr_, &fn_exp_fused_sdr_, &fn_exp_finish_,
                &fn_enc0_hdr_, &fn_enc0_sdr_,
                &fn_swin_c64_, &fn_merge1_enc2_u4_, &fn_merge2_b0_u4_, &fn_merge2_b0_wpw1_u4_,
                &fn_swin_c128_u4_, &fn_swin_c128_wpw1_u4_, &fn_swin_b1_b4_persist_,
                &fn_exp_128_96_u4_, &fn_exp_128_96_wpw1_u4_, &fn_exp_96_64_u4_,
                &fn_dec1_dec0_hdr_, &fn_dec1_dec0_sdr_,
                &fn_post_recon_hdr_, &fn_post_recon_sdr_,
                &fn_output_filter_hdr_f16_, &fn_output_filter_hdr_r11_, &fn_output_filter_gen_
            };
            for (auto* p : fns) {
                if (*p && vk_.DestroyCuFunctionNVX) { vk_.DestroyCuFunctionNVX(dev_, *p, nullptr); *p = VK_NULL_HANDLE; }
            }
            if (cu_mod_ && vk_.DestroyCuModuleNVX) { vk_.DestroyCuModuleNVX(dev_, cu_mod_, nullptr); cu_mod_ = VK_NULL_HANDLE; }

            destroy_image(tex_hist_[0]);   destroy_image(tex_hist_[1]);   destroy_image(tex_reduced_);
            destroy_image(tex_mhist_[0]);  destroy_image(tex_mhist_[1]);
            destroy_image(tex_latent_[0]); destroy_image(tex_latent_[1]);
            destroy_buffer(act_buf_);
            destroy_buffer(weights_buf_);
            destroy_buffer(weights_upload_buf_);

            if (smp_linear_ && vk_.DestroySampler) { vk_.DestroySampler(dev_, smp_linear_, nullptr); smp_linear_ = VK_NULL_HANDLE; }
            if (smp_point_  && vk_.DestroySampler) { vk_.DestroySampler(dev_, smp_point_,  nullptr); smp_point_  = VK_NULL_HANDLE; }
        }
        weights_blob_sz_ = 0;
        weights_uploaded_ = false;
        inst_ = VK_NULL_HANDLE; pd_ = VK_NULL_HANDLE; dev_ = VK_NULL_HANDLE;
        rw_ = rh_ = ow_ = oh_ = 0;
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
    struct SwinOffsets {
        uint64_t gamma1_h2, gamma2_h2, B_h2, bp_h2, b1_h2, b2_h2;
        uint64_t Wm, bm_h2, We, be_h2;
        uint64_t Wqk_u4, Wv_u4, Wp_u4, W1_u4, W2_u4;
    };

    odd_vk::VkFuncs  vk_{};
    VkInstance       inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice pd_   = VK_NULL_HANDLE;
    VkDevice         dev_  = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    int rw_ = 0, rh_ = 0, fw_ = 0, fh_ = 0, ow_ = 0, oh_ = 0, dw_ = 0, dh_ = 0;
    int ping_ = 0, frame_idx_ = 0;
    bool needs_clear_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    float sigma1_ = 1.0f, sigma2_ = 1.0f, post_s_ = 0.5f;
    FastFilterWeights fwt_{};

    VkCuModuleNVX   cu_mod_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_clear_ = VK_NULL_HANDLE, fn_exp_fused_hdr_ = VK_NULL_HANDLE, fn_exp_fused_sdr_ = VK_NULL_HANDLE, fn_exp_finish_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_enc0_hdr_ = VK_NULL_HANDLE, fn_enc0_sdr_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_swin_c64_ = VK_NULL_HANDLE, fn_merge1_enc2_u4_ = VK_NULL_HANDLE, fn_merge2_b0_u4_ = VK_NULL_HANDLE, fn_merge2_b0_wpw1_u4_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_swin_c128_u4_ = VK_NULL_HANDLE, fn_swin_c128_wpw1_u4_ = VK_NULL_HANDLE, fn_swin_b1_b4_persist_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_exp_128_96_u4_ = VK_NULL_HANDLE, fn_exp_128_96_wpw1_u4_ = VK_NULL_HANDLE, fn_exp_96_64_u4_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_dec1_dec0_hdr_ = VK_NULL_HANDLE, fn_dec1_dec0_sdr_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_post_recon_hdr_ = VK_NULL_HANDLE, fn_post_recon_sdr_ = VK_NULL_HANDLE;
    VkCuFunctionNVX fn_output_filter_hdr_f16_ = VK_NULL_HANDLE, fn_output_filter_hdr_r11_ = VK_NULL_HANDLE, fn_output_filter_gen_ = VK_NULL_HANDLE;

    GpuBuffer weights_buf_, weights_upload_buf_;
    size_t weights_blob_sz_ = 0;
    bool weights_uploaded_ = false;
    uint64_t w_enc0_W_ = 0, w_enc0_b_h2_ = 0, w_enc0_T_ = 0;
    uint64_t w_dec0_W_ = 0, w_dec0_b_h2_ = 0, w_dec0_tab_ = 0;
    SwinOffsets swin_[10]{};

    GpuBuffer act_buf_;
    uint64_t off_motion_col_ = 0, off_rf0_ = 0, off_disp_4b_ = 0;
    uint64_t off_exp_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0, off_bsync_ = 0;
    uint64_t off_enc0_ = 0, off_skip1_ = 0, off_skip2_ = 0, off_b0_ = 0, off_b1_ = 0, off_e2_ = 0, off_e1_ = 0;

    GpuImage tex_hist_[2], tex_reduced_, tex_mhist_[2], tex_latent_[2];
    VkSampler smp_linear_ = VK_NULL_HANDLE, smp_point_ = VK_NULL_HANDLE;

    uint64_t wva(uint64_t off)    const { return weights_buf_.bda + off; }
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

    bool pack_and_stage_weights(const ModelM& m) {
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

} // namespace bpm
