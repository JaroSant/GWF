# rejection_poisson_gpu.py
import numpy as np
import cupy as cp

kernel_code = r'''
extern "C" {

#define MAX_K 64

__device__ double lcg_uniform(unsigned long long *state) {
    *state = (*state) * 2862933555777941757ULL + 3037000493ULL;
    unsigned long long x = (*state >> 11);
    return (double)x * (1.0 / 9007199254740992.0);
}

__device__ double normal_boxmuller(unsigned long long *state) {
    double u1 = lcg_uniform(state);
    double u2 = lcg_uniform(state);
    double r = sqrt(-2.0 * log(fmax(u1, 1e-300)));
    return r * cos(6.283185307179586 * u2);
}

__device__ int poisson_sample(double lambda, unsigned long long *state) {
    if (lambda <= 0.0) return 0;
    if (lambda < 30.0) {
        double L = exp(-lambda);
        int k = 0;
        double p = 1.0;
        while (true) {
            k++;
            p *= lcg_uniform(state);
            if (p <= L) return k - 1;
            if (k > 10000) return k - 1;
        }
    } else {
        double z = normal_boxmuller(state);
        double val = lambda + sqrt(lambda) * z;
        int k = (int)floor(val + 0.5);
        return k < 0 ? 0 : k;
    }
}

__global__
void sample_dirichlet_via_poisson(
    const double *alpha,
    const double *sigma,
    const int K,
    const double theta,
    const int n_samples,
    const unsigned long long seed0,
    int *out_m,
    int *out_count
) {
    if (K > MAX_K) return;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_seed =
        seed0 ^ ((unsigned long long)tid * 0x9e3779b97f4a7c15ULL);

    double lgamma_alpha_sum = 0.0;
    for (int i = 0; i < K; ++i)
        lgamma_alpha_sum += lgamma(alpha[i]);

    int m_local[MAX_K];

    while (atomicAdd(out_count, 0) < n_samples) {
        int Msum = 0;
        for (int i = 0; i < K; ++i) {
            int mi = poisson_sample(sigma[i], &local_seed);
            m_local[i] = mi;
            Msum += mi;
        }

        double log_num = 0.0;
        for (int i = 0; i < K; ++i)
            log_num += lgamma(alpha[i] + (double)m_local[i]);

        double log_accept =
            log_num - lgamma_alpha_sum
            - lgamma(theta + (double)Msum)
            + lgamma(theta);

        double logu = log(fmax(lcg_uniform(&local_seed), 1e-300));
        if (logu <= log_accept) {
            int idx = atomicAdd(out_count, 1);
            if (idx < n_samples) {
                int base = idx * K;
                for (int i = 0; i < K; ++i)
                    out_m[base + i] = m_local[i];
            }
        }
    }
}
}
'''

# compile kernel
_kernel = cp.RawKernel(kernel_code, 'sample_dirichlet_via_poisson', options=('--std=c++11',))

def sample_exp_tilted_dirichlet_poisson_gpu(alpha, sigma, n_samples, rng, block=128, grid=256):
    """
    GPU rejection sampler using product-Poisson proposals.

    Parameters
    ----------
    alpha : array-like, shape (K,)
    sigma : array-like, shape (K,)
    n_samples : int
    block, grid : launch parameters (tune)
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    K = alpha.size
    if K != sigma.size:
        raise ValueError("alpha and sigma must have same length")
    MAX_K = 64
    if K > MAX_K:
        raise ValueError(f"K={K} > MAX_K={MAX_K}. Recompile kernel with larger MAX_K.")

    theta = float(alpha.sum())

    # allocate outputs on GPU
    out_m = cp.empty((n_samples, K), dtype=cp.int32)
    out_count = cp.zeros(1, dtype=cp.int32)

    # device arrays (will be read-only)
    alpha_d = cp.asarray(alpha)
    sigma_d = cp.asarray(sigma)

    seed = int(rng.integers(0, 2 ** 31 - 1).item())

    _kernel((grid,), (block,),
            (alpha_d, sigma_d, np.int32(K), np.float64(theta),
             np.int32(n_samples), seed, out_m, out_count))

    cp.cuda.Stream.null.synchronize()

    # copy back accepted m's (as numpy ints)
    m_arr = cp.asnumpy(out_m)
    # Note: the kernel writes exactly into first n_samples rows (maybe extras if overrun),
    # but out_count gives the number actually accepted (should be >= n_samples but we check).
    accepted = int(cp.asnumpy(out_count)[0])
    if accepted < n_samples:
        raise RuntimeError(f"GPU kernel finished but collected only {accepted} < {n_samples} samples")
    # take first n_samples rows
    m_arr = m_arr[:n_samples, :].astype(np.int64)
    g = np.random.gamma(shape=alpha + m_arr, scale=1.0)   # shape broadcasting works
    x = g / g.sum(axis=1, keepdims=True)
    return x
