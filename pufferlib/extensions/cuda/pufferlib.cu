#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace pufferlib {

__host__ __device__ void puff_advantage_row_cuda(float* values, float* rewards, float* dones, float* truncations,
        float* importance, float* advantages, float gamma, float lambda,
        float rho_clip, float c_clip, int horizon) {
    float lastpufferlam = 0;
    for (int t = horizon-2; t >= 0; t--) {
        if (dones[t] || truncations[t]) {
            lastpufferlam = 0;
            advantages[t] = 0;
            continue;
        }

        int t_next = t + 1;
        float nextnonterminal = 1.0 - dones[t_next];
        float nextcontiguous = 1.0 - fminf(dones[t_next] + truncations[t_next], 1.0f);
        float rho_t = fminf(importance[t], rho_clip);
        float c_t = fminf(importance[t], c_clip);
        float delta = rho_t*(rewards[t_next] + gamma*values[t_next]*nextnonterminal - values[t]);
        lastpufferlam = delta + gamma*lambda*c_t*lastpufferlam*nextcontiguous;
        advantages[t] = lastpufferlam;
    }
}

void vtrace_check_cuda(torch::Tensor values, torch::Tensor rewards,
        torch::Tensor dones, torch::Tensor truncations, torch::Tensor importance, torch::Tensor advantages,
        int num_steps, int horizon) {

    // Validate input tensors
    torch::Device device = values.device();
    for (const torch::Tensor& t : {values, rewards, dones, truncations, importance, advantages}) {
        TORCH_CHECK(t.dim() == 2, "Tensor must be 2D");
        TORCH_CHECK(t.device() == device, "All tensors must be on same device");
        TORCH_CHECK(t.size(0) == num_steps, "First dimension must match num_steps");
        TORCH_CHECK(t.size(1) == horizon, "Second dimension must match horizon");
        TORCH_CHECK(t.dtype() == torch::kFloat32, "All tensors must be float32");
        if (!t.is_contiguous()) {
            t.contiguous();
        }
    }
}

 // [num_steps, horizon]
__global__ void puff_advantage_kernel(float* values, float* rewards,
        float* dones, float* truncations, float* importance, float* advantages, float gamma,
        float lambda, float rho_clip, float c_clip, int num_steps, int horizon) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= num_steps) {
        return;
    }
    int offset = row*horizon;
    puff_advantage_row_cuda(values + offset, rewards + offset, dones + offset, truncations + offset,
        importance + offset, advantages + offset, gamma, lambda, rho_clip, c_clip, horizon);
}

// One warp walks 32 trajectories in reverse. Stage just 16 steps at a time so
// long horizons keep coalesced I/O without increasing shared memory per block.
constexpr int PUFF_TILE_ROWS = 32;
constexpr int PUFF_TILE_STEPS = 16;

__global__ void puff_advantage_tile_kernel(const float* values, const float* rewards,
        const float* dones, const float* truncations, const float* importance, float* advantages, float gamma,
        float lambda, float rho_clip, float c_clip, int num_steps, int horizon) {
    // Each half-warp transfers one row. Two padding slots spread the transposed
    // accesses over all 32 banks, while the recurrence reads one step per warp.
    constexpr int width = PUFF_TILE_STEPS;
    constexpr int stride = PUFF_TILE_ROWS + 2;
    __shared__ float v[width][stride], r[width][stride], d[width][stride],
                     tr[width][stride], imp[width][stride];

    const int row0 = blockIdx.x * PUFF_TILE_ROWS;
    const int rows = min(PUFF_TILE_ROWS, num_steps - row0);
    const int lane = threadIdx.x;
    float next_v = 0, next_r = 0, next_d = 0, next_tr = 0, lastpufferlam = 0;
    for (int end = horizon; end > 0; end -= width) {
        const int col = lane % width;
        const int step = end - width + col;
        // Pad a partial leading strip on the left. Only real steps are written back.
        #pragma unroll
        for (int i = lane / width; i < PUFF_TILE_ROWS; i += 2) {
            if (i < rows) {
                const long long src = (long long)(row0 + i)*horizon + max(0, step);
                v[col][i] = values[src];
                r[col][i] = rewards[src];
                d[col][i] = dones[src];
                tr[col][i] = truncations[src];
                imp[col][i] = importance[src];
            }
        }
        __syncwarp();

        if (lane < rows) {
            #pragma unroll
            for (int t = width - 1; t >= 0; --t) {
                float nextnonterminal = 1.0f - next_d;
                float nextcontiguous = 1.0f - fminf(next_d + next_tr, 1.0f);
                float rho_t = fminf(imp[t][lane], rho_clip);
                float c_t = fminf(imp[t][lane], c_clip);
                float delta = rho_t * (next_r + gamma*next_v*nextnonterminal - v[t][lane]);
                // Match the fused multiply-add of the row kernel after unrolling.
                lastpufferlam = fmaf(gamma*lambda*c_t*lastpufferlam, nextcontiguous, delta);
                if (d[t][lane] || tr[t][lane] || end - width + t == horizon - 1) {
                    lastpufferlam = 0;
                }
                imp[t][lane] = lastpufferlam;
                next_v = v[t][lane];
                next_r = r[t][lane];
                next_d = d[t][lane];
                next_tr = tr[t][lane];
            }
        }
        __syncwarp();

        // Preserve the caller's last column, which has no next observation.
        #pragma unroll
        for (int i = lane / width; i < PUFF_TILE_ROWS; i += 2) {
            if (i < rows && step >= 0 && step < horizon - 1) {
                advantages[(long long)(row0 + i)*horizon + step] = imp[col][i];
            }
        }
        __syncwarp();
    }
}

void compute_puff_advantage_cuda(torch::Tensor values, torch::Tensor rewards,
        torch::Tensor dones, torch::Tensor truncations, torch::Tensor importance, torch::Tensor advantages,
        double gamma, double lambda, double rho_clip, double c_clip) {
    int num_steps = values.size(0);
    int horizon = values.size(1);
    vtrace_check_cuda(values, rewards, dones, truncations, importance, advantages, num_steps, horizon);
    TORCH_CHECK(values.is_cuda(), "All tensors must be on GPU");

    if (horizon >= PUFF_TILE_STEPS) {
        int blocks = (num_steps + PUFF_TILE_ROWS - 1) / PUFF_TILE_ROWS;
        puff_advantage_tile_kernel<<<blocks, PUFF_TILE_ROWS>>>(
            values.data_ptr<float>(),
            rewards.data_ptr<float>(),
            dones.data_ptr<float>(),
            truncations.data_ptr<float>(),
            importance.data_ptr<float>(),
            advantages.data_ptr<float>(),
            gamma,
            lambda,
            rho_clip,
            c_clip,
            num_steps,
            horizon
        );
    } else {
        int threads_per_block = 256;
        int blocks = (num_steps + threads_per_block - 1) / threads_per_block;

        puff_advantage_kernel<<<blocks, threads_per_block>>>(
            values.data_ptr<float>(),
            rewards.data_ptr<float>(),
            dones.data_ptr<float>(),
            truncations.data_ptr<float>(),
            importance.data_ptr<float>(),
            advantages.data_ptr<float>(),
            gamma,
            lambda,
            rho_clip,
            c_clip,
            num_steps,
            horizon
        );
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
  m.impl("compute_puff_advantage", &compute_puff_advantage_cuda);
}

}
