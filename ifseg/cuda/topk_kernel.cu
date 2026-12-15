#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#define ALPHA_THRESHOLD (1.0f / 255.0f)
#define MAX_K 32

__global__ void topk_weights_fwd_kernel(
    const uint32_t n_isects,
    const float *__restrict__ means2d,         // [nnz, 2]
    const float *__restrict__ conics,          // [nnz, 3]
    const float *__restrict__ opacities,       // [nnz]
    const int32_t *__restrict__ gaussian_ids,  // [nnz]
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,  // [tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,   // [n_isects]
    const uint32_t K,
    int32_t *__restrict__ out_ids,             // [H * W * K]
    float *__restrict__ out_ws,                // [H * W * K]
    float *__restrict__ out_alpha              // [H * W]
) {
    const uint32_t tile_id = blockIdx.y * tile_width + blockIdx.x;
    const uint32_t i = blockIdx.y * tile_size + threadIdx.y;
    const uint32_t j = blockIdx.x * tile_size + threadIdx.x;

    const float px = static_cast<float>(j) + 0.5f;
    const float py = static_cast<float>(i) + 0.5f;
    const int32_t pix_id = static_cast<int32_t>(i * image_width + j);

    const bool inside = (i < image_height && j < image_width);
    bool done = !inside;

    const int32_t range_start = tile_offsets[tile_id];
    const int32_t range_end =
        (tile_id == tile_width * tile_height - 1) ? static_cast<int32_t>(n_isects) : tile_offsets[tile_id + 1];

    const uint32_t block_size = blockDim.x * blockDim.y;
    const uint32_t num_batches = (range_end - range_start + block_size - 1) / block_size;
    const uint32_t tr = threadIdx.y * blockDim.x + threadIdx.x;

    extern __shared__ int s_mem[];
    int32_t *id_batch = reinterpret_cast<int32_t *>(s_mem);
    float3 *xy_opac_batch = reinterpret_cast<float3 *>(&id_batch[block_size]);
    float3 *conic_batch = reinterpret_cast<float3 *>(&xy_opac_batch[block_size]);

    int32_t top_ids[MAX_K];
    float top_ws[MAX_K];
#pragma unroll
    for (uint32_t k = 0; k < MAX_K; ++k) {
        top_ids[k] = -1;
        top_ws[k] = 0.0f;
    }
    float min_w = 0.0f;
    uint32_t min_slot = 0;
    float T = 1.0f;

    for (uint32_t b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= static_cast<int>(block_size)) {
            break;
        }
        const int32_t batch_start = range_start + static_cast<int32_t>(block_size * b);
        const int32_t idx = batch_start + static_cast<int32_t>(tr);
        if (idx < range_end) {
            const int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            xy_opac_batch[tr] = make_float3(means2d[2 * g], means2d[2 * g + 1], opacities[g]);
            conic_batch[tr] = make_float3(conics[3 * g], conics[3 * g + 1], conics[3 * g + 2]);
        }
        __syncthreads();

        const int32_t batch_size = min(static_cast<int32_t>(block_size), range_end - batch_start);
        for (int32_t t = 0; t < batch_size && !done; ++t) {
            const float3 conic = conic_batch[t];
            const float3 xy_opac = xy_opac_batch[t];
            const float dx = xy_opac.x - px;
            const float dy = xy_opac.y - py;
            const float sigma = 0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
            const float alpha = fminf(0.999f, xy_opac.z * __expf(-sigma));
            if (sigma < 0.0f || alpha < ALPHA_THRESHOLD) {
                continue;
            }
            const float next_T = T * (1.0f - alpha);
            if (next_T <= 1e-4f) {
                done = true;
                break;
            }
            const float vis = alpha * T;
            if (vis > min_w) {
                const int32_t raw_g = id_batch[t];
                top_ids[min_slot] = gaussian_ids[raw_g];
                top_ws[min_slot] = vis;

                float cur_min = top_ws[0];
                uint32_t cur_slot = 0;
                for (uint32_t k = 1; k < K; ++k) {
                    if (top_ws[k] < cur_min) {
                        cur_min = top_ws[k];
                        cur_slot = k;
                    }
                }
                min_w = cur_min;
                min_slot = cur_slot;
            }
            T = next_T;
        }
    }

    if (inside) {
        // Insertion sort top_ws descending so k=0 is highest-weight Gaussian
        for (uint32_t a = 1; a < K; ++a) {
            const float key_w = top_ws[a];
            const int32_t key_id = top_ids[a];
            int32_t b = static_cast<int32_t>(a) - 1;
            while (b >= 0 && top_ws[b] < key_w) {
                top_ws[b + 1] = top_ws[b];
                top_ids[b + 1] = top_ids[b];
                --b;
            }
            top_ws[b + 1] = key_w;
            top_ids[b + 1] = key_id;
        }
        out_alpha[pix_id] = 1.0f - T;
        int32_t *dst_id = out_ids + static_cast<int64_t>(pix_id) * K;
        float *dst_w = out_ws + static_cast<int64_t>(pix_id) * K;
        for (uint32_t k = 0; k < K; ++k) {
            dst_id[k] = top_ids[k];
            dst_w[k] = top_ws[k];
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> topk_weights_fwd(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const torch::Tensor &gaussian_ids,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    int64_t image_width,
    int64_t image_height,
    int64_t tile_size,
    int64_t K
) {
    TORCH_CHECK(means2d.is_cuda(), "means2d must be CUDA tensor");
    TORCH_CHECK(K >= 1 && K <= MAX_K, "K must be in [1, 32]");

    const uint32_t W = static_cast<uint32_t>(image_width);
    const uint32_t H = static_cast<uint32_t>(image_height);
    const uint32_t ts = static_cast<uint32_t>(tile_size);
    const uint32_t tile_width = static_cast<uint32_t>(tile_offsets.size(1));
    const uint32_t tile_height = static_cast<uint32_t>(tile_offsets.size(0));
    const uint32_t n_isects = static_cast<uint32_t>(flatten_ids.size(0));

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(means2d.device());
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(means2d.device());
    torch::Tensor out_ids = torch::full({H, W, K}, -1, opts_i);
    torch::Tensor out_ws = torch::zeros({H, W, K}, opts_f);
    torch::Tensor out_alpha = torch::zeros({H, W}, opts_f);

    if (tile_width == 0 || tile_height == 0 || n_isects == 0) {
        return {out_ids, out_ws, out_alpha};
    }

    const dim3 block(ts, ts, 1);
    const dim3 grid(tile_width, tile_height, 1);
    const size_t shmem = static_cast<size_t>(ts * ts) * (sizeof(int32_t) + sizeof(float3) + sizeof(float3));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    topk_weights_fwd_kernel<<<grid, block, shmem, stream>>>(
        n_isects,
        means2d.data_ptr<float>(),
        conics.data_ptr<float>(),
        opacities.data_ptr<float>(),
        gaussian_ids.data_ptr<int32_t>(),
        W,
        H,
        ts,
        tile_width,
        tile_height,
        tile_offsets.data_ptr<int32_t>(),
        flatten_ids.data_ptr<int32_t>(),
        static_cast<uint32_t>(K),
        out_ids.data_ptr<int32_t>(),
        out_ws.data_ptr<float>(),
        out_alpha.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_ids, out_ws, out_alpha};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("topk_weights_fwd", &topk_weights_fwd, "Top-K Gaussian termination weights forward (CUDA)");
}
