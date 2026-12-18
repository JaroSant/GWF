import cupy as cp
import numpy as np

# ---- CUDA kernel: K-dimensional Gillespie ----
gillespie_kernel = cp.RawKernel(r'''
#include <curand_kernel.h>

extern "C" __global__
void gillespie(int n_runs,
                  int K,
                  int* __restrict__ populations,   // shape (n_runs, K)
                  const float* __restrict__ sigma, // shape (K,)
                  const float* __restrict__ theta, // shape (K,)
                  float max_time,
                  unsigned long long seed)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_runs) return;

    // RNG per thread
    curandState rng;
    curand_init(seed, tid, 0, &rng);

    // Offsets
    const int base = tid * K;

    // Precompute sum(theta)
    float theta_sum = 0.0f;
    for (int i = 0; i < K; ++i) theta_sum += theta[i];

    // Simulation
    float t = 0.0f;

    while (t < max_time) {
        // l1 norm of n
        int pop_sum = 0;
        for (int i = 0; i < K; ++i) pop_sum += populations[base + i];

        // total rate
        float total = 0.0f;

        // births
        for (int i = 0; i < K; ++i) {
            int ni = populations[base + i];
            total += 0.5f * sigma[i] * (theta[i] + (float)ni);
        }
        // deaths
        float common = 0.5f * (pop_sum + theta_sum - 1.0f);
        for (int i = 0; i < K; ++i) {
            int ni = populations[base + i];
            total += (ni > 0 ? (float)ni * common : 0.0f);
        }

        if (total <= 0.0f) break;

        // next event time
        float u = curand_uniform(&rng);
        float tau = -logf(u) / total;
        if (t + tau >= max_time) break;
        t += tau;

        // which event?
        float r = curand_uniform(&rng) * total;
        float acc = 0.0f;

        // births first
        bool done = false;
        for (int i = 0; i < K; ++i) {
            int ni = populations[base + i];
            float rate = 0.5f * sigma[i] * (theta[i] + (float)ni);
            acc += rate;
            if (r < acc) {
                populations[base + i] = ni + 1;
                done = true;
                break;
            }
        }
        if (done) continue;

        // deaths
        for (int i = 0; i < K; ++i) {
            int ni = populations[base + i];
            float rate = (ni > 0 ? (float)ni * common : 0.0f);
            acc += rate;
            if (r < acc) {
                if (ni > 0) populations[base + i] = ni - 1;
                break;
            }
        }
    }
}
''', 'gillespie')

def Gillespie_kernel_gpu_parallel(n_runs, initial_population, sigma, theta, max_time, cupy_rng):
    """
    K-dimensional Gillespie on GPU (CUDA). Final states only.

    Parameters
    ----------
    n_runs : int
        Number of independent trajectories.
    initial_population : array-like, shape (K,) or (n_runs, K)
        Initial counts per coordinate. If 1D, it is broadcast to all runs.
    sigma : array-like, shape (K,)
        Birth-rate multipliers s_i.
    theta : array-like, shape (K,)
        Theta parameters.
    max_time : float
        Simulate until this time.
    seed : int
        RNG seed for per-thread curand_init.

    Returns
    -------
    populations : cupy.ndarray, shape (n_runs, K), dtype=int32
        Final states at time <= max_time.
    """
    seed_int = int(cupy_rng.integers(0, 2 ** 63 - 1).item())
    sigma = cp.asarray(sigma, dtype=cp.float32)
    theta = cp.asarray(theta, dtype=cp.float32)
    K = int(sigma.size)
    assert theta.size == K, "theta and sigma must have same length"
    init = cp.asarray(initial_population, dtype=cp.int32)
    if init.ndim == 1:
        populations = cp.tile(init[None, :], (n_runs, 1))
    else:
        assert init.shape == (n_runs, K), "initial_population must be (K,) or (n_runs, K)"
        populations = init.copy()

    n_runs32 = np.int32(n_runs)
    K32 = np.int32(K)
    max_time32 = np.float32(max_time)
    seed64 = np.uint64(seed_int)

    threads = 128
    blocks = (n_runs + threads - 1) // threads

    gillespie_kernel((blocks,), (threads,),
                        (n_runs32, K32, populations, sigma, theta, max_time32, seed64))
    return populations