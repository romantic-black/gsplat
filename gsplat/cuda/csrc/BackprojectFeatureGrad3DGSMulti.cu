#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "Common.h"
#include "Rasterization.h"

namespace gsplat {

namespace cg = cooperative_groups;

__device__ __forceinline__ float map_to_feat_coord(
    const uint32_t pix,
    const uint32_t image_size,
    const uint32_t feat_size
) {
    if (image_size <= 1 || feat_size <= 1) {
        return 0.0f;
    }
    return static_cast<float>(pix) * static_cast<float>(feat_size - 1) /
           static_cast<float>(image_size - 1);
}

__global__ void backproject_feature_grad_3dgs_multi_camera_kernel_baseline(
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
    const bool *__restrict__ pair_valid_mask, // [V, image_height, image_width], 1=valid
    const float *__restrict__ grad_feat_sum, // [num_gaussians, C]
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const float weight_threshold,
    float *__restrict__ grad_feat2d // [V, Hf, Wf, C]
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
    const float u = map_to_feat_coord(j, image_width, feat_w);
    const float v = map_to_feat_coord(i, image_height, feat_h);
    const float uu = fminf(fmaxf(u, 0.0f), static_cast<float>(feat_w - 1));
    const float vv = fminf(fmaxf(v, 0.0f), static_cast<float>(feat_h - 1));
    const uint32_t u0 = static_cast<uint32_t>(floorf(uu));
    const uint32_t v0 = static_cast<uint32_t>(floorf(vv));
    const uint32_t u1 = min(u0 + 1, feat_w - 1);
    const uint32_t v1 = min(v0 + 1, feat_h - 1);
    const float wx = uu - static_cast<float>(u0);
    const float wy = vv - static_cast<float>(v0);
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w01 = wx * (1.0f - wy);
    const float w10 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    const uint64_t cam_base = static_cast<uint64_t>(cam_id) * feat_h * feat_w * channels;
    const uint64_t base00 = cam_base + (static_cast<uint64_t>(v0) * feat_w + u0) * channels;
    const uint64_t base01 = cam_base + (static_cast<uint64_t>(v0) * feat_w + u1) * channels;
    const uint64_t base10 = cam_base + (static_cast<uint64_t>(v1) * feat_w + u0) * channels;
    const uint64_t base11 = cam_base + (static_cast<uint64_t>(v1) * feat_w + u1) * channels;

    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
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
            if (vis >= weight_threshold) {
                const int32_t g_local = id_batch[t];
                const int64_t g_global = packed_global_gaussian_ids[g_local];
                if (g_global >= 0) {
                    for (uint32_t c = 0; c < channels; ++c) {
                        const float grad = vis * grad_feat_sum[g_global * channels + c];
                        atomicAdd(&grad_feat2d[base00 + c], w00 * grad);
                        atomicAdd(&grad_feat2d[base01 + c], w01 * grad);
                        atomicAdd(&grad_feat2d[base10 + c], w10 * grad);
                        atomicAdd(&grad_feat2d[base11 + c], w11 * grad);
                    }
                }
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

__global__ void backproject_feature_grad_3dgs_multi_camera_kernel_shared_patch(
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
    const bool *__restrict__ pair_valid_mask, // [V, image_height, image_width], 1=valid
    const float *__restrict__ grad_feat_sum,
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const float weight_threshold,
    const uint32_t max_patch_h,
    const uint32_t max_patch_w,
    float *__restrict__ grad_feat2d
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

    const uint32_t pix_j0 = tile_j * tile_size;
    const uint32_t pix_i0 = tile_i * tile_size;
    const uint32_t pix_j1 = min(pix_j0 + tile_size - 1, image_width - 1);
    const uint32_t pix_i1 = min(pix_i0 + tile_size - 1, image_height - 1);
    const float u_min = map_to_feat_coord(pix_j0, image_width, feat_w);
    const float u_max = map_to_feat_coord(pix_j1, image_width, feat_w);
    const float v_min = map_to_feat_coord(pix_i0, image_height, feat_h);
    const float v_max = map_to_feat_coord(pix_i1, image_height, feat_h);
    const uint32_t patch_u0 = min(static_cast<uint32_t>(floorf(u_min)), feat_w - 1);
    const uint32_t patch_v0 = min(static_cast<uint32_t>(floorf(v_min)), feat_h - 1);
    const uint32_t patch_u1 = min(static_cast<uint32_t>(floorf(u_max)) + 1, feat_w - 1);
    const uint32_t patch_v1 = min(static_cast<uint32_t>(floorf(v_max)) + 1, feat_h - 1);
    const uint32_t patch_w = patch_u1 - patch_u0 + 1;
    const uint32_t patch_h = patch_v1 - patch_v0 + 1;
    if (patch_w > max_patch_w || patch_h > max_patch_h) {
        return;
    }

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);
    vec3 *conic_batch = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]);
    float *s_patch = reinterpret_cast<float *>(&conic_batch[block_size]);
    const uint32_t patch_elems = patch_h * max_patch_w * channels;

    for (uint32_t idx = block.thread_rank(); idx < patch_elems; idx += block_size) {
        s_patch[idx] = 0.0f;
    }
    block.sync();

    float trans = 1.0f;
    const float u = map_to_feat_coord(j, image_width, feat_w);
    const float v = map_to_feat_coord(i, image_height, feat_h);
    const float uu = fminf(fmaxf(u, 0.0f), static_cast<float>(feat_w - 1));
    const float vv = fminf(fmaxf(v, 0.0f), static_cast<float>(feat_h - 1));
    const uint32_t u0 = static_cast<uint32_t>(floorf(uu));
    const uint32_t v0 = static_cast<uint32_t>(floorf(vv));
    const uint32_t u1 = min(u0 + 1, feat_w - 1);
    const uint32_t v1 = min(v0 + 1, feat_h - 1);
    const float wx = uu - static_cast<float>(u0);
    const float wy = vv - static_cast<float>(v0);
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w01 = wx * (1.0f - wy);
    const float w10 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    const uint32_t lu0 = u0 - patch_u0;
    const uint32_t lv0 = v0 - patch_v0;
    const uint32_t lu1 = u1 - patch_u0;
    const uint32_t lv1 = v1 - patch_v0;
    const uint64_t lbase00 = (static_cast<uint64_t>(lv0) * max_patch_w + lu0) * channels;
    const uint64_t lbase01 = (static_cast<uint64_t>(lv0) * max_patch_w + lu1) * channels;
    const uint64_t lbase10 = (static_cast<uint64_t>(lv1) * max_patch_w + lu0) * channels;
    const uint64_t lbase11 = (static_cast<uint64_t>(lv1) * max_patch_w + lu1) * channels;

    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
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
            if (vis >= weight_threshold) {
                const int32_t g_local = id_batch[t];
                const int64_t g_global = packed_global_gaussian_ids[g_local];
                if (g_global >= 0) {
                    for (uint32_t c = 0; c < channels; ++c) {
                        const float grad = vis * grad_feat_sum[g_global * channels + c];
                        atomicAdd(&s_patch[lbase00 + c], w00 * grad);
                        atomicAdd(&s_patch[lbase01 + c], w01 * grad);
                        atomicAdd(&s_patch[lbase10 + c], w10 * grad);
                        atomicAdd(&s_patch[lbase11 + c], w11 * grad);
                    }
                }
            }
            const float next_trans = trans * (1.0f - alpha);
            if (next_trans <= 1e-4f) {
                done = true;
                break;
            }
            trans = next_trans;
        }
    }
    block.sync();

    const uint64_t cam_base = static_cast<uint64_t>(cam_id) * feat_h * feat_w * channels;
    const uint32_t active_patch_elems = patch_h * patch_w * channels;
    for (uint32_t idx = block.thread_rank(); idx < active_patch_elems; idx += block_size) {
        const uint32_t c = idx % channels;
        const uint32_t uv = idx / channels;
        const uint32_t lu = uv % patch_w;
        const uint32_t lv = uv / patch_w;
        const uint32_t gu = patch_u0 + lu;
        const uint32_t gv = patch_v0 + lv;
        const uint64_t local_idx = (static_cast<uint64_t>(lv) * max_patch_w + lu) * channels + c;
        const uint64_t global_idx = cam_base + (static_cast<uint64_t>(gv) * feat_w + gu) * channels + c;
        atomicAdd(&grad_feat2d[global_idx], s_patch[local_idx]);
    }
}

void launch_backproject_feature_grad_3dgs_multi_camera_kernel(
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
    const at::Tensor grad_feat_sum,
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const at::optional<at::Tensor> pair_valid_mask,
    const float weight_threshold,
    at::Tensor grad_feat2d
) {
    const uint32_t N = means2d.size(0);
    const uint32_t n_images = tile_offsets.size(0);
    const uint32_t tile_height = tile_offsets.size(1);
    const uint32_t tile_width = tile_offsets.size(2);
    const uint32_t n_isects = flatten_ids.size(0);

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, n_images};
    const int64_t base_shmem = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));

    const float scale_x = (image_width > 1 && feat_w > 1)
                              ? static_cast<float>(feat_w - 1) / static_cast<float>(image_width - 1)
                              : 0.0f;
    const float scale_y = (image_height > 1 && feat_h > 1)
                              ? static_cast<float>(feat_h - 1) / static_cast<float>(image_height - 1)
                              : 0.0f;
    const uint32_t max_patch_w = min(
        feat_w,
        static_cast<uint32_t>(ceilf(static_cast<float>(tile_size - 1) * scale_x) + 2.0f)
    );
    const uint32_t max_patch_h = min(
        feat_h,
        static_cast<uint32_t>(ceilf(static_cast<float>(tile_size - 1) * scale_y) + 2.0f)
    );

    const int64_t patch_shmem =
        static_cast<int64_t>(max_patch_h) * max_patch_w * channels * sizeof(float);
    const int64_t total_shmem = base_shmem + patch_shmem;

    int max_dynamic_shmem = 0;
    cudaDeviceGetAttribute(
        &max_dynamic_shmem,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        at::cuda::current_device()
    );
    const bool use_shared_patch = (total_shmem > 0) && (total_shmem <= max_dynamic_shmem);

    if (use_shared_patch) {
        if (cudaFuncSetAttribute(
                backproject_feature_grad_3dgs_multi_camera_kernel_shared_patch,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                total_shmem
            ) != cudaSuccess) {
            AT_ERROR("Failed to set dynamic shared memory for shared-patch backward kernel.");
        }
        backproject_feature_grad_3dgs_multi_camera_kernel_shared_patch
            <<<grid, threads, total_shmem, at::cuda::getCurrentCUDAStream()>>>(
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
                pair_valid_mask.has_value() ? pair_valid_mask.value().data_ptr<bool>() : nullptr,
                grad_feat_sum.data_ptr<float>(),
                feat_h,
                feat_w,
                channels,
                weight_threshold,
                max_patch_h,
                max_patch_w,
                grad_feat2d.data_ptr<float>()
            );
        return;
    }

    if (cudaFuncSetAttribute(
            backproject_feature_grad_3dgs_multi_camera_kernel_baseline,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            base_shmem
        ) != cudaSuccess) {
        AT_ERROR("Failed to set dynamic shared memory for baseline backward kernel.");
    }
    backproject_feature_grad_3dgs_multi_camera_kernel_baseline
        <<<grid, threads, base_shmem, at::cuda::getCurrentCUDAStream()>>>(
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
            pair_valid_mask.has_value() ? pair_valid_mask.value().data_ptr<bool>() : nullptr,
            grad_feat_sum.data_ptr<float>(),
            feat_h,
            feat_w,
            channels,
            weight_threshold,
            grad_feat2d.data_ptr<float>()
        );
}

} // namespace gsplat
