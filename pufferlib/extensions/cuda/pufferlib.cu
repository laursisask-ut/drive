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

// Same recurrence as puff_advantage_row_cuda, one thread per row, but on a tile of rows staged in
// shared memory. Rows are 4*horizon bytes apart, so per-thread row walks touch a different cache
// line for every load; here the block copies its contiguous tile with coalesced accesses instead.
// The tile is stored step-major (tile[t*TILE_ROWS + row]) so the row threads never share a bank.
#define PUFF_TILE_ROWS 32
#define PUFF_TILE_THREADS 128
#define PUFF_TILE_MAX_HORIZON 64

__global__ void puff_advantage_tile_kernel(const float* values, const float* rewards,
        const float* dones, const float* truncations, const float* importance, float* advantages, float gamma,
        float lambda, float rho_clip, float c_clip, int num_steps, int horizon) {
    extern __shared__ float tile[];
    const int plane = PUFF_TILE_ROWS*horizon;
    float* v = tile;
    float* r = v + plane;
    float* d = r + plane;
    float* tr = d + plane;
    float* imp = tr + plane;
    float* adv = imp + plane;

    const int row0 = blockIdx.x*PUFF_TILE_ROWS;
    const int rows = min(PUFF_TILE_ROWS, num_steps - row0);
    const int count = rows*horizon;
    const long long base = (long long)row0*horizon;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int s = (i % horizon)*PUFF_TILE_ROWS + i/horizon;
        v[s] = values[base + i];
        r[s] = rewards[base + i];
        d[s] = dones[base + i];
        tr[s] = truncations[base + i];
        imp[s] = importance[base + i];
    }
    __syncthreads();

    if (threadIdx.x < rows) {
        const int row = threadIdx.x;
        float lastpufferlam = 0;
        for (int t = horizon-2; t >= 0; t--) {
            const int s = t*PUFF_TILE_ROWS + row;
            const int s_next = s + PUFF_TILE_ROWS;
            if (d[s] || tr[s]) {
                lastpufferlam = 0;
                adv[s] = 0;
                continue;
            }

            float nextnonterminal = 1.0 - d[s_next];
            float nextcontiguous = 1.0 - fminf(d[s_next] + tr[s_next], 1.0f);
            float rho_t = fminf(imp[s], rho_clip);
            float c_t = fminf(imp[s], c_clip);
            float delta = rho_t*(r[s_next] + gamma*v[s_next]*nextnonterminal - v[s]);
            lastpufferlam = delta + gamma*lambda*c_t*lastpufferlam*nextcontiguous;
            adv[s] = lastpufferlam;
        }
    }
    __syncthreads();

    // As in the row kernel, the last step of every row is left untouched.
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int t = i % horizon;
        if (t < horizon-1) {
            advantages[base + i] = adv[t*PUFF_TILE_ROWS + i/horizon];
        }
    }
}

void compute_puff_advantage_cuda(torch::Tensor values, torch::Tensor rewards,
        torch::Tensor dones, torch::Tensor truncations, torch::Tensor importance, torch::Tensor advantages,
        double gamma, double lambda, double rho_clip, double c_clip) {
    int num_steps = values.size(0);
    int horizon = values.size(1);
    vtrace_check_cuda(values, rewards, dones, truncations, importance, advantages, num_steps, horizon);
    TORCH_CHECK(values.is_cuda(), "All tensors must be on GPU");

    if (horizon <= PUFF_TILE_MAX_HORIZON) {
        int blocks = (num_steps + PUFF_TILE_ROWS - 1) / PUFF_TILE_ROWS;
        size_t tile_bytes = 6*PUFF_TILE_ROWS*horizon*sizeof(float);
        puff_advantage_tile_kernel<<<blocks, PUFF_TILE_THREADS, tile_bytes>>>(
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
