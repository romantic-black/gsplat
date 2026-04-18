#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Rasterization.h"

namespace gsplat {

namespace cg = cooperative_groups;

template <int CHANNELS>
__global__ void backproject_feature_grad_3dgs_camera_shard_kernel(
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
    const int32_t *__restrict__ tile_offsets_cam,
    const int32_t *__restrict__ flatten_ids,
    const int32_t flatten_base,
    const int32_t flatten_end,
    const int64_t *__restrict__ packed_global_gaussian_ids,
    const float *__restrict__ grad_feat_sum, // [num_gaussians, C]
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels_runtime,
    const bool *__restrict__ pair_valid_mask, // [image_height, image_width], 1=valid
    const float weight_threshold,
    float *__restrict__ grad_feat2d // [Hf, Wf, C]
) {
    auto block = cg::this_thread_block();
    const uint32_t tile_i = block.group_index().x;
    const uint32_t tile_j = block.group_index().y;
    const uint32_t tile_id = tile_i * tile_width + tile_j;
    const uint32_t i = tile_i * tile_size + block.thread_index().y;
    const uint32_t j = tile_j * tile_size + block.thread_index().x;

    const bool inside = (i < image_height && j < image_width);
    bool done = !inside;
    if (pair_valid_mask != nullptr && !done) {
        const uint32_t pix_id = i * image_width + j;
        done = !pair_valid_mask[pix_id];
    }
    if (flatten_end <= flatten_base) {
        return;
    }

    const int32_t isect_range_start = tile_offsets_cam[tile_id];
    const int32_t isect_range_end =
        (tile_id == tile_width * tile_height - 1) ? flatten_end : tile_offsets_cam[tile_id + 1];
    if (isect_range_end <= isect_range_start) {
        return;
    }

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
    const float u = (image_width > 1 && feat_w > 1)
                        ? static_cast<float>(j) * static_cast<float>(feat_w - 1) /
                              static_cast<float>(image_width - 1)
                        : 0.0f;
    const float v = (image_height > 1 && feat_h > 1)
                        ? static_cast<float>(i) * static_cast<float>(feat_h - 1) /
                              static_cast<float>(image_height - 1)
                        : 0.0f;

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

    const uint64_t base00 = (static_cast<uint64_t>(v0) * feat_w + u0) * channels_runtime;
    const uint64_t base01 = (static_cast<uint64_t>(v0) * feat_w + u1) * channels_runtime;
    const uint64_t base10 = (static_cast<uint64_t>(v1) * feat_w + u0) * channels_runtime;
    const uint64_t base11 = (static_cast<uint64_t>(v1) * feat_w + u1) * channels_runtime;

    const uint32_t tr = block.thread_rank();
    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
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
                    if (CHANNELS > 0) {
#pragma unroll
                        for (int c = 0; c < CHANNELS; ++c) {
                            const float grad = vis * grad_feat_sum[g_global * channels_runtime + c];
                            atomicAdd(&grad_feat2d[base00 + c], w00 * grad);
                            atomicAdd(&grad_feat2d[base01 + c], w01 * grad);
                            atomicAdd(&grad_feat2d[base10 + c], w10 * grad);
                            atomicAdd(&grad_feat2d[base11 + c], w11 * grad);
                        }
                    } else {
                        for (uint32_t c = 0; c < channels_runtime; ++c) {
                            const float grad = vis * grad_feat_sum[g_global * channels_runtime + c];
                            atomicAdd(&grad_feat2d[base00 + c], w00 * grad);
                            atomicAdd(&grad_feat2d[base01 + c], w01 * grad);
                            atomicAdd(&grad_feat2d[base10 + c], w10 * grad);
                            atomicAdd(&grad_feat2d[base11 + c], w11 * grad);
                        }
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

void launch_backproject_feature_grad_3dgs_camera_shard_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const at::Tensor tile_offsets_cam,
    const at::Tensor flatten_ids,
    const int32_t flatten_base,
    const int32_t flatten_end,
    const at::Tensor packed_global_gaussian_ids,
    const at::Tensor grad_feat_sum,
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const at::optional<at::Tensor> pair_valid_mask_cam,
    const float weight_threshold,
    at::Tensor grad_feat2d_cam
) {
    const uint32_t N = means2d.size(0);
    const uint32_t tile_height = tile_offsets_cam.size(0);
    const uint32_t tile_width = tile_offsets_cam.size(1);
    const uint32_t n_isects = flatten_ids.size(0);
    (void)n_isects;

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, 1};
    const int64_t shmem_size = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));
    if (cudaFuncSetAttribute(
            backproject_feature_grad_3dgs_camera_shard_kernel<0>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem_size
        ) != cudaSuccess) {
        AT_ERROR("Failed to set maximum shared memory size for camera-shard backward kernel.");
    }

#define __LAUNCH_SHARD__(CVAL)                                                                 \
    backproject_feature_grad_3dgs_camera_shard_kernel<CVAL>                                    \
        <<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(                    \
            range_start,                                                                        \
            range_end,                                                                          \
            N,                                                                                  \
            n_isects,                                                                           \
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),                               \
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),                                \
            opacities.data_ptr<float>(),                                                        \
            image_width,                                                                        \
            image_height,                                                                       \
            tile_size,                                                                          \
            tile_width,                                                                         \
            tile_height,                                                                        \
            tile_offsets_cam.data_ptr<int32_t>(),                                               \
            flatten_ids.data_ptr<int32_t>(),                                                    \
            flatten_base,                                                                       \
            flatten_end,                                                                        \
            packed_global_gaussian_ids.data_ptr<int64_t>(),                                     \
            grad_feat_sum.data_ptr<float>(),                                                    \
            feat_h,                                                                             \
            feat_w,                                                                             \
            channels,                                                                           \
            pair_valid_mask_cam.has_value() ? pair_valid_mask_cam.value().data_ptr<bool>() : nullptr, \
            weight_threshold,                                                                   \
            grad_feat2d_cam.data_ptr<float>()                                                   \
        )

    switch (channels) {
    case 8:
        __LAUNCH_SHARD__(8);
        break;
    case 16:
        __LAUNCH_SHARD__(16);
        break;
    case 32:
        __LAUNCH_SHARD__(32);
        break;
    default:
        __LAUNCH_SHARD__(0);
        break;
    }
#undef __LAUNCH_SHARD__
}

template <int CHANNELS>
__global__ void backproject_feature_grad_3dgs_camera_shard_gated_kernel(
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
    const int32_t *__restrict__ tile_offsets_cam,
    const int32_t *__restrict__ flatten_ids,
    const int32_t flatten_base,
    const int32_t flatten_end,
    const int64_t *__restrict__ packed_global_gaussian_ids,
    const float *__restrict__ gate_image_cam, // [H, W]
    const float *__restrict__ grad_feat_sum,
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels_runtime,
    const float weight_threshold,
    float *__restrict__ grad_feat2d
) {
    auto block = cg::this_thread_block();
    const uint32_t tile_i = block.group_index().x;
    const uint32_t tile_j = block.group_index().y;
    const uint32_t tile_id = tile_i * tile_width + tile_j;
    const uint32_t i = tile_i * tile_size + block.thread_index().y;
    const uint32_t j = tile_j * tile_size + block.thread_index().x;

    const bool inside = (i < image_height && j < image_width);
    bool done = !inside;
    if (flatten_end <= flatten_base) {
        return;
    }

    const int32_t isect_range_start = tile_offsets_cam[tile_id];
    const int32_t isect_range_end =
        (tile_id == tile_width * tile_height - 1) ? flatten_end : tile_offsets_cam[tile_id + 1];
    if (isect_range_end <= isect_range_start) {
        return;
    }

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
    const float u = (image_width > 1 && feat_w > 1)
                        ? static_cast<float>(j) * static_cast<float>(feat_w - 1) /
                              static_cast<float>(image_width - 1)
                        : 0.0f;
    const float v = (image_height > 1 && feat_h > 1)
                        ? static_cast<float>(i) * static_cast<float>(feat_h - 1) /
                              static_cast<float>(image_height - 1)
                        : 0.0f;
    const float gate = inside ? gate_image_cam[i * image_width + j] : 0.0f;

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

    const uint64_t base00 = (static_cast<uint64_t>(v0) * feat_w + u0) * channels_runtime;
    const uint64_t base01 = (static_cast<uint64_t>(v0) * feat_w + u1) * channels_runtime;
    const uint64_t base10 = (static_cast<uint64_t>(v1) * feat_w + u0) * channels_runtime;
    const uint64_t base11 = (static_cast<uint64_t>(v1) * feat_w + u1) * channels_runtime;

    const uint32_t tr = block.thread_rank();
    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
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
            if (vis_eff >= weight_threshold) {
                const int32_t g_local = id_batch[t];
                const int64_t g_global = packed_global_gaussian_ids[g_local];
                if (g_global >= 0) {
                    if (CHANNELS > 0) {
#pragma unroll
                        for (int c = 0; c < CHANNELS; ++c) {
                            const float grad = vis_eff * grad_feat_sum[g_global * channels_runtime + c];
                            atomicAdd(&grad_feat2d[base00 + c], w00 * grad);
                            atomicAdd(&grad_feat2d[base01 + c], w01 * grad);
                            atomicAdd(&grad_feat2d[base10 + c], w10 * grad);
                            atomicAdd(&grad_feat2d[base11 + c], w11 * grad);
                        }
                    } else {
                        for (uint32_t c = 0; c < channels_runtime; ++c) {
                            const float grad = vis_eff * grad_feat_sum[g_global * channels_runtime + c];
                            atomicAdd(&grad_feat2d[base00 + c], w00 * grad);
                            atomicAdd(&grad_feat2d[base01 + c], w01 * grad);
                            atomicAdd(&grad_feat2d[base10 + c], w10 * grad);
                            atomicAdd(&grad_feat2d[base11 + c], w11 * grad);
                        }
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

void launch_backproject_feature_grad_3dgs_camera_shard_gated_kernel(
    const uint32_t range_start,
    const uint32_t range_end,
    const at::Tensor means2d,
    const at::Tensor conics,
    const at::Tensor opacities,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const at::Tensor tile_offsets_cam,
    const at::Tensor flatten_ids,
    const int32_t flatten_base,
    const int32_t flatten_end,
    const at::Tensor packed_global_gaussian_ids,
    const at::Tensor gate_image_cam,
    const at::Tensor grad_feat_sum,
    const uint32_t feat_h,
    const uint32_t feat_w,
    const uint32_t channels,
    const float weight_threshold,
    at::Tensor grad_feat2d_cam
) {
    const uint32_t N = means2d.size(0);
    const uint32_t tile_height = tile_offsets_cam.size(0);
    const uint32_t tile_width = tile_offsets_cam.size(1);
    const uint32_t n_isects = flatten_ids.size(0);
    (void)n_isects;

    dim3 threads = {tile_size, tile_size, 1};
    dim3 grid = {tile_height, tile_width, 1};
    const int64_t shmem_size = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3));
    if (cudaFuncSetAttribute(
            backproject_feature_grad_3dgs_camera_shard_gated_kernel<0>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem_size
        ) != cudaSuccess) {
        AT_ERROR("Failed to set maximum shared memory size for gated camera-shard backward kernel.");
    }

#define __LAUNCH_SHARD_GATED__(CVAL)                                                            \
    backproject_feature_grad_3dgs_camera_shard_gated_kernel<CVAL>                               \
        <<<grid, threads, shmem_size, at::cuda::getCurrentCUDAStream()>>>(                      \
            range_start,                                                                          \
            range_end,                                                                            \
            N,                                                                                    \
            n_isects,                                                                             \
            reinterpret_cast<vec2 *>(means2d.data_ptr<float>()),                                 \
            reinterpret_cast<vec3 *>(conics.data_ptr<float>()),                                  \
            opacities.data_ptr<float>(),                                                          \
            image_width,                                                                          \
            image_height,                                                                         \
            tile_size,                                                                            \
            tile_width,                                                                           \
            tile_height,                                                                          \
            tile_offsets_cam.data_ptr<int32_t>(),                                                 \
            flatten_ids.data_ptr<int32_t>(),                                                      \
            flatten_base,                                                                         \
            flatten_end,                                                                          \
            packed_global_gaussian_ids.data_ptr<int64_t>(),                                       \
            gate_image_cam.data_ptr<float>(),                                                     \
            grad_feat_sum.data_ptr<float>(),                                                      \
            feat_h,                                                                               \
            feat_w,                                                                               \
            channels,                                                                             \
            weight_threshold,                                                                     \
            grad_feat2d_cam.data_ptr<float>()                                                     \
        )

    switch (channels) {
    case 8:
        __LAUNCH_SHARD_GATED__(8);
        break;
    case 16:
        __LAUNCH_SHARD_GATED__(16);
        break;
    case 32:
        __LAUNCH_SHARD_GATED__(32);
        break;
    default:
        __LAUNCH_SHARD_GATED__(0);
        break;
    }
#undef __LAUNCH_SHARD_GATED__
}

} // namespace gsplat
