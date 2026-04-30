#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Rasterization.h"

namespace gsplat {

namespace cg = cooperative_groups;

__device__ __forceinline__ float bilinear_sample_hwc_multi(
    const float *__restrict__ feat2d, // [V, Hf, Wf, C]
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const uint32_t cam_id,
    const float u,
    const float v,
    const uint32_t c
) {
    if (feat_h == 0 || feat_w == 0) {
        return 0.0f;
    }
    const float uu = fminf(fmaxf(u, 0.0f), static_cast<float>(feat_w - 1));
    const float vv = fminf(fmaxf(v, 0.0f), static_cast<float>(feat_h - 1));

    const uint32_t u0 = static_cast<uint32_t>(floorf(uu));
    const uint32_t v0 = static_cast<uint32_t>(floorf(vv));
    const uint32_t u1 = min(u0 + 1, feat_w - 1);
    const uint32_t v1 = min(v0 + 1, feat_h - 1);
    const float wx = uu - static_cast<float>(u0);
    const float wy = vv - static_cast<float>(v0);

    const uint64_t cam_base = static_cast<uint64_t>(cam_id) * feat_h * feat_w * channels;
    const uint64_t idx00 = cam_base + (static_cast<uint64_t>(v0) * feat_w + u0) * channels + c;
    const uint64_t idx01 = cam_base + (static_cast<uint64_t>(v0) * feat_w + u1) * channels + c;
    const uint64_t idx10 = cam_base + (static_cast<uint64_t>(v1) * feat_w + u0) * channels + c;
    const uint64_t idx11 = cam_base + (static_cast<uint64_t>(v1) * feat_w + u1) * channels + c;

    const float f00 = feat2d[idx00];
    const float f01 = feat2d[idx01];
    const float f10 = feat2d[idx10];
    const float f11 = feat2d[idx11];
    const float f0 = f00 * (1.0f - wx) + f01 * wx;
    const float f1 = f10 * (1.0f - wx) + f11 * wx;
    return f0 * (1.0f - wy) + f1 * wy;
}

__global__ void rasterize_and_backproject_3dgs_multi_camera_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const uint32_t N,
    const uint32_t n_isects,
    const vec2 *__restrict__ means2d,       // [N, 2]
    const vec3 *__restrict__ conics,        // [N, 3]
    const float *__restrict__ opacities,    // [N]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t n_images,
    const int32_t *__restrict__ tile_offsets, // [V, tile_h, tile_w]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    const int64_t *__restrict__ packed_global_gaussian_ids, // [N]
    const float *__restrict__ feat2d, // [V, Hf, Wf, C]
    const bool *__restrict__ pair_valid_mask, // [V, image_height, image_width], 1=valid
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const float weight_threshold,
    const bool return_support,
    float *__restrict__ feat_sum,           // [num_gaussians, C]
    float *__restrict__ weight_sum_feature, // [num_gaussians]
    float *__restrict__ weight_sum_support, // [num_gaussians]
    float *__restrict__ weight_sum_view_feature, // [V, num_gaussians] or nullptr
    const uint32_t num_gaussians,
    int64_t *__restrict__ pair_count_total, // [1]
    int64_t *__restrict__ pair_count_threshold // [1]
) {
    auto block = cg::this_thread_block();
    const uint32_t cam_id = block.group_index().z;
    const uint32_t tile_i = block.group_index().x;
    const uint32_t tile_j = block.group_index().y;
    if (cam_id >= n_images) {
        return;
    }

    const uint32_t image_tile_count = tile_height * tile_width;
    const uint32_t local_tile_id = tile_i * tile_width + tile_j;
    const uint32_t global_tile_id = cam_id * image_tile_count + local_tile_id;

    const uint32_t i = tile_i * tile_size + block.thread_index().y;
    const uint32_t j = tile_j * tile_size + block.thread_index().x;
    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
    const bool inside = (i < image_height && j < image_width);
    bool done = !inside;
    if (pair_valid_mask != nullptr) {
        pair_valid_mask += static_cast<uint64_t>(cam_id) * image_height * image_width;
        if (!done) {
            const uint32_t pix_id = i * image_width + j;
            done = !pair_valid_mask[pix_id];
        }
    }

    const int32_t isect_range_start = tile_offsets[global_tile_id];
    const int32_t isect_range_end = (global_tile_id == n_images * image_tile_count - 1)
                                        ? static_cast<int32_t>(n_isects)
                                        : tile_offsets[global_tile_id + 1];

    const uint32_t block_size = block.size();
    const uint32_t num_batches = (isect_range_end - isect_range_start + block_size - 1) / block_size;
    if (range_start >= num_batches) {
        return;
    }

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
    vec3 *conic_batch = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);

    float trans = 1.0f;
    const float u = (inside && image_width > 1 && feat_w > 1)
                        ? static_cast<float>(j) * static_cast<float>(feat_w - 1) /
                              static_cast<float>(image_width - 1)
                        : 0.0f;
    const float v = (inside && image_height > 1 && feat_h > 1)
                        ? static_cast<float>(i) * static_cast<float>(feat_h - 1) /
                              static_cast<float>(image_height - 1)
                        : 0.0f;

    const uint32_t tr = block.thread_rank();
    for (uint32_t b = range_start; b < min(range_end, num_batches); ++b) {
        if (__syncthreads_count(done) >= block_size) {
            break;
        }

        const uint32_t batch_start = isect_range_start + block_size * b;
        const uint32_t idx = batch_start + tr;
        if (idx < static_cast<uint32_t>(isect_range_end)) {
            const int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            const vec2 xy = means2d[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opacities[g]};
            conic_batch[tr] = conics[g];
        }
        block.sync();

        const uint32_t batch_size = min(block_size, static_cast<uint32_t>(isect_range_end - batch_start));
        for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
            const vec3 conic = conic_batch[t];
            const vec3 xy_opac = xy_opacity_batch[t];
            const float opac = xy_opac.z;
            const vec2 delta = {xy_opac.x - px, xy_opac.y - py};
            const float sigma = 0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            const float alpha = min(0.999f, opac * __expf(-sigma));
            if (sigma < 0.0f || alpha < ALPHA_THRESHOLD) {
                continue;
            }

            const float vis = alpha * trans;
            const int32_t g_local = id_batch[t];
            const int64_t g_global = packed_global_gaussian_ids[g_local];
            if (g_global >= 0 && return_support) {
                atomicAdd(&weight_sum_support[g_global], vis);
            }
            if (g_global >= 0) {
                atomicAdd(reinterpret_cast<unsigned long long *>(pair_count_total), 1ULL);
            }
            if (g_global >= 0 && vis >= weight_threshold) {
                atomicAdd(&weight_sum_feature[g_global], vis);
                if (weight_sum_view_feature != nullptr && num_gaussians > 0) {
                    atomicAdd(
                        &weight_sum_view_feature[
                            static_cast<uint64_t>(cam_id) * num_gaussians + static_cast<uint64_t>(g_global)
                        ],
                        vis
                    );
                }
                for (uint32_t c = 0; c < channels; ++c) {
                    const float fv =
                        bilinear_sample_hwc_multi(feat2d, feat_h, feat_w, channels, cam_id, u, v, c);
                    atomicAdd(&feat_sum[g_global * channels + c], vis * fv);
                }
                atomicAdd(reinterpret_cast<unsigned long long *>(pair_count_threshold), 1ULL);
            }

            const float next_trans = trans * (1.0f - alpha);
            if (next_trans <= 1e-4f) {
                done = true;
                break;
            }
            trans = next_trans;
        }
    }
}

void launch_rasterize_and_backproject_3dgs_multi_camera_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const at::Tensor tile_offsets,
    const at::Tensor flatten_ids,
    const at::Tensor packed_global_gaussian_ids,
    const at::Tensor feat2d,
    const at::optional<at::Tensor> pair_valid_mask,
    const float weight_threshold,
    const bool return_support,
    at::Tensor feat_sum,
    at::Tensor weight_sum_feature,
    at::Tensor weight_sum_support,
    at::Tensor pair_count_total,
    at::Tensor pair_count_threshold
) {
    const uint32_t N = means2d.size(0);
    const uint32_t n_images = tile_offsets.size(0);
    const uint32_t tile_height = tile_offsets.size(1);
    const uint32_t tile_width = tile_offsets.size(2);
    const uint32_t n_isects = flatten_ids.size(0);
    const uint32_t feat_h = feat2d.size(1);
    const uint32_t feat_w = feat2d.size(2);
    const uint32_t channels = feat2d.size(3);

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, n_images};
    const int64_t shmem_size =
        tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));

    if (cudaFuncSetAttribute(
            rasterize_and_backproject_3dgs_multi_camera_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem_size
        ) != cudaSuccess) {
        AT_ERROR(
            "Failed to set maximum shared memory size (requested ",
            shmem_size,
            " bytes), try lowering tile_size."
        );
    }

    rasterize_and_backproject_3dgs_multi_camera_kernel
        <<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(
            range_start,
            range_end,
            N,
            n_isects,
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
            opacities.data_ptr<float>(),
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            n_images,
            tile_offsets.data_ptr<int32_t>(),
            flatten_ids.data_ptr<int32_t>(),
            packed_global_gaussian_ids.data_ptr<int64_t>(),
            feat2d.data_ptr<float>(),
            pair_valid_mask.has_value() ? pair_valid_mask.value().data_ptr<bool>() : nullptr,
            feat_h,
            feat_w,
            channels,
            weight_threshold,
            return_support,
            feat_sum.data_ptr<float>(),
            weight_sum_feature.data_ptr<float>(),
            weight_sum_support.data_ptr<float>(),
            nullptr,
            0,
            pair_count_total.data_ptr<int64_t>(),
            pair_count_threshold.data_ptr<int64_t>()
        );
}

__global__ void compute_current_obs_code_kernel(
    const float *__restrict__ weight_sum_view_feature, // [V, N]
    const uint32_t n_images,
    const uint32_t num_gaussians,
    const float obs_eps,
    float *__restrict__ obs_code // [N, 2]
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_gaussians) {
        return;
    }
    float rho = 0.0f;
    float max_rho = 0.0f;
    for (uint32_t v = 0; v < n_images; ++v) {
        const float r = weight_sum_view_feature[static_cast<uint64_t>(v) * num_gaussians + i];
        rho += r;
        max_rho = fmaxf(max_rho, r);
    }
    const float rho_code = log1pf(fmaxf(rho, 0.0f));
    float overlap = 0.0f;
    if (rho > 0.0f) {
        overlap = (rho - max_rho) / (rho + obs_eps);
        overlap = fminf(fmaxf(overlap, 0.0f), 1.0f);
    }
    obs_code[static_cast<uint64_t>(i) * 2 + 0] = rho_code;
    obs_code[static_cast<uint64_t>(i) * 2 + 1] = overlap;
}

void launch_rasterize_and_backproject_3dgs_multi_camera_obs_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const at::Tensor tile_offsets,
    const at::Tensor flatten_ids,
    const at::Tensor packed_global_gaussian_ids,
    const at::Tensor feat2d,
    const at::optional<at::Tensor> pair_valid_mask,
    const float weight_threshold,
    const bool return_support,
    const float obs_eps,
    at::Tensor feat_sum,
    at::Tensor weight_sum_feature,
    at::Tensor weight_sum_support,
    at::Tensor weight_sum_view_feature,
    at::Tensor obs_code,
    at::Tensor pair_count_total,
    at::Tensor pair_count_threshold
) {
    const uint32_t N = means2d.size(0);
    const uint32_t n_images = tile_offsets.size(0);
    const uint32_t tile_height = tile_offsets.size(1);
    const uint32_t tile_width = tile_offsets.size(2);
    const uint32_t n_isects = flatten_ids.size(0);
    const uint32_t feat_h = feat2d.size(1);
    const uint32_t feat_w = feat2d.size(2);
    const uint32_t channels = feat2d.size(3);
    const uint32_t num_gaussians = static_cast<uint32_t>(weight_sum_feature.size(0));

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, n_images};
    const int64_t shmem_size =
        tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));

    if (cudaFuncSetAttribute(
            rasterize_and_backproject_3dgs_multi_camera_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem_size
        ) != cudaSuccess) {
        AT_ERROR(
            "Failed to set maximum shared memory size (requested ",
            shmem_size,
            " bytes), try lowering tile_size."
        );
    }

    rasterize_and_backproject_3dgs_multi_camera_kernel
        <<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(
            range_start,
            range_end,
            N,
            n_isects,
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
            opacities.data_ptr<float>(),
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            n_images,
            tile_offsets.data_ptr<int32_t>(),
            flatten_ids.data_ptr<int32_t>(),
            packed_global_gaussian_ids.data_ptr<int64_t>(),
            feat2d.data_ptr<float>(),
            pair_valid_mask.has_value() ? pair_valid_mask.value().data_ptr<bool>() : nullptr,
            feat_h,
            feat_w,
            channels,
            weight_threshold,
            return_support,
            feat_sum.data_ptr<float>(),
            weight_sum_feature.data_ptr<float>(),
            weight_sum_support.data_ptr<float>(),
            weight_sum_view_feature.data_ptr<float>(),
            num_gaussians,
            pair_count_total.data_ptr<int64_t>(),
            pair_count_threshold.data_ptr<int64_t>()
        );

    const int threads_obs = 256;
    const int blocks_obs = (static_cast<int>(num_gaussians) + threads_obs - 1) / threads_obs;
    if (blocks_obs > 0) {
        compute_current_obs_code_kernel<<<blocks_obs, threads_obs, 0, at::cuda::getCurrentCUDAStream()>>>(
            weight_sum_view_feature.data_ptr<float>(),
            n_images,
            num_gaussians,
            obs_eps,
            obs_code.data_ptr<float>()
        );
    }
}

__global__ void rasterize_and_backproject_3dgs_multi_camera_gated_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const uint32_t N,
    const uint32_t n_isects,
    const vec2 *__restrict__ means2d,
    const vec3 *__restrict__ conics,
    const float *__restrict__ opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t n_images,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    const int64_t *__restrict__ packed_global_gaussian_ids,
    const float *__restrict__ feat2d,
    const float *__restrict__ gate_image, // [V, H, W]
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const float weight_threshold,
    const bool return_support,
    float *__restrict__ feat_sum,
    float *__restrict__ weight_sum_feature,
    float *__restrict__ weight_sum_support,
    int64_t *__restrict__ pair_count_total,
    int64_t *__restrict__ pair_count_threshold
) {
    auto block = cg::this_thread_block();
    const uint32_t cam_id = block.group_index().z;
    const uint32_t tile_i = block.group_index().x;
    const uint32_t tile_j = block.group_index().y;
    if (cam_id >= n_images) {
        return;
    }
    const uint32_t image_tile_count = tile_height * tile_width;
    const uint32_t local_tile_id = tile_i * tile_width + tile_j;
    const uint32_t global_tile_id = cam_id * image_tile_count + local_tile_id;

    const uint32_t i = tile_i * tile_size + block.thread_index().y;
    const uint32_t j = tile_j * tile_size + block.thread_index().x;
    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
    const bool inside = (i < image_height && j < image_width);
    bool done = !inside;

    const int32_t isect_range_start = tile_offsets[global_tile_id];
    const int32_t isect_range_end = (global_tile_id == n_images * image_tile_count - 1)
                                        ? static_cast<int32_t>(n_isects)
                                        : tile_offsets[global_tile_id + 1];
    const uint32_t block_size = block.size();
    const uint32_t num_batches = (isect_range_end - isect_range_start + block_size - 1) / block_size;
    if (range_start >= num_batches) {
        return;
    }

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
    vec3 *conic_batch = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);

    float trans = 1.0f;
    const float u = (inside && image_width > 1 && feat_w > 1)
                        ? static_cast<float>(j) * static_cast<float>(feat_w - 1) /
                              static_cast<float>(image_width - 1)
                        : 0.0f;
    const float v = (inside && image_height > 1 && feat_h > 1)
                        ? static_cast<float>(i) * static_cast<float>(feat_h - 1) /
                              static_cast<float>(image_height - 1)
                        : 0.0f;
    const float gate = inside ? gate_image[(cam_id * image_height + i) * image_width + j] : 0.0f;

    const uint32_t tr = block.thread_rank();
    for (uint32_t b = range_start; b < min(range_end, num_batches); ++b) {
        if (__syncthreads_count(done) >= block_size) {
            break;
        }
        const uint32_t batch_start = isect_range_start + block_size * b;
        const uint32_t idx = batch_start + tr;
        if (idx < static_cast<uint32_t>(isect_range_end)) {
            const int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            const vec2 xy = means2d[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opacities[g]};
            conic_batch[tr] = conics[g];
        }
        block.sync();
        const uint32_t batch_size = min(block_size, static_cast<uint32_t>(isect_range_end - batch_start));
        for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
            const vec3 conic = conic_batch[t];
            const vec3 xy_opac = xy_opacity_batch[t];
            const float opac = xy_opac.z;
            const vec2 delta = {xy_opac.x - px, xy_opac.y - py};
            const float sigma = 0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            const float alpha = min(0.999f, opac * __expf(-sigma));
            if (sigma < 0.0f || alpha < ALPHA_THRESHOLD) {
                continue;
            }
            const float vis = alpha * trans;
            const float vis_eff = vis * gate;
            const int32_t g_local = id_batch[t];
            const int64_t g_global = packed_global_gaussian_ids[g_local];
            if (g_global >= 0 && return_support) {
                atomicAdd(&weight_sum_support[g_global], vis_eff);
            }
            if (g_global >= 0) {
                atomicAdd(reinterpret_cast<unsigned long long *>(pair_count_total), 1ULL);
            }
            if (g_global >= 0 && vis_eff >= weight_threshold) {
                atomicAdd(&weight_sum_feature[g_global], vis_eff);
                for (uint32_t c = 0; c < channels; ++c) {
                    const float fv =
                        bilinear_sample_hwc_multi(feat2d, feat_h, feat_w, channels, cam_id, u, v, c);
                    atomicAdd(&feat_sum[g_global * channels + c], vis_eff * fv);
                }
                atomicAdd(reinterpret_cast<unsigned long long *>(pair_count_threshold), 1ULL);
            }

            const float next_trans = trans * (1.0f - alpha);
            if (next_trans <= 1e-4f) {
                done = true;
                break;
            }
            trans = next_trans;
        }
    }
}

void launch_rasterize_and_backproject_3dgs_multi_camera_gated_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const at::Tensor tile_offsets,
    const at::Tensor flatten_ids,
    const at::Tensor packed_global_gaussian_ids,
    const at::Tensor feat2d,
    const at::Tensor gate_image,
    const float weight_threshold,
    const bool return_support,
    at::Tensor feat_sum,
    at::Tensor weight_sum_feature,
    at::Tensor weight_sum_support,
    at::Tensor pair_count_total,
    at::Tensor pair_count_threshold
) {
    const uint32_t N = means2d.size(0);
    const uint32_t n_images = tile_offsets.size(0);
    const uint32_t tile_height = tile_offsets.size(1);
    const uint32_t tile_width = tile_offsets.size(2);
    const uint32_t n_isects = flatten_ids.size(0);
    const uint32_t feat_h = feat2d.size(1);
    const uint32_t feat_w = feat2d.size(2);
    const uint32_t channels = feat2d.size(3);

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, n_images};
    const int64_t shmem_size =
        tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));
    if (cudaFuncSetAttribute(
            rasterize_and_backproject_3dgs_multi_camera_gated_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem_size
        ) != cudaSuccess) {
        AT_ERROR("Failed to set maximum shared memory size for gated multi-camera kernel.");
    }

    rasterize_and_backproject_3dgs_multi_camera_gated_kernel
        <<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(
            range_start,
            range_end,
            N,
            n_isects,
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),
            opacities.data_ptr<float>(),
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            n_images,
            tile_offsets.data_ptr<int32_t>(),
            flatten_ids.data_ptr<int32_t>(),
            packed_global_gaussian_ids.data_ptr<int64_t>(),
            feat2d.data_ptr<float>(),
            gate_image.data_ptr<float>(),
            feat_h,
            feat_w,
            channels,
            weight_threshold,
            return_support,
            feat_sum.data_ptr<float>(),
            weight_sum_feature.data_ptr<float>(),
            weight_sum_support.data_ptr<float>(),
            pair_count_total.data_ptr<int64_t>(),
            pair_count_threshold.data_ptr<int64_t>()
        );
}

} // namespace gsplat
