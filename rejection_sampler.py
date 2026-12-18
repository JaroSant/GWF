import numpy as np
import cupy as cp

kernel_code = r'''
extern "C" {

__device__ double lcg_rand(unsigned long long *seed) {
    *seed = *seed * 2862933555777941757ULL + 3037000493ULL;
    // take top 53 bits -> uniform in [0,1)
    unsigned long long x = (*seed >> 11);            // keep 53 bits
    return (double)x * (1.0 / 9007199254740992.0);   // 2^53
}

__device__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ double gamma_sample(double shape, unsigned long long *seed) {
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    while (true) {
        double u1 = lcg_rand(seed);
        double u2 = lcg_rand(seed);
        double z = sqrt(-2.0 * log(u1)) * cos(6.28318530718 * u2);
        double v = 1.0 + c * z;
        if (v <= 0) continue;
        v = v * v * v;
        double u3 = lcg_rand(seed);
        if (u3 < 1.0 - 0.0331 * z*z*z*z)
            return d * v;
        if (log(u3) < 0.5 * z*z + d * (1 - v + log(v)))
            return d * v;
    }
}

__device__ double gamma_sample_generic(double shape, unsigned long long *seed) {
    if (shape < 1.0) {
        double g = gamma_sample(shape + 1.0, seed);
        double u = lcg_rand(seed);
        return g * pow(u, 1.0 / shape);
    } else {
        return gamma_sample(shape, seed);
    }
}

__global__
void sample_exp_tilted_dirichlet_kernel(
    const double* alpha,
    const double* sigma,
    const int K,
    const double maxsigma,
    const int n_samples,
    unsigned long long seed,
    double* out,
    int* out_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_seed = splitmix64(seed ^ (unsigned long long)tid);

    while (atomicAdd(out_count, 0) < n_samples) {

        // sample gamma vector
        double sum = 0.0;
        double g[32];   // supports K <= 32 safely

        for (int i = 0; i < K; ++i) {
            g[i] = gamma_sample_generic(alpha[i], &local_seed);
            sum += g[i];
        }

        // normalize to simplex + compute <s,x>
        double dot = 0.0;
        for (int i = 0; i < K; ++i) {
            g[i] /= sum;
            dot += sigma[i] * g[i];
        }

        double logu = log(lcg_rand(&local_seed));
        if (logu < dot - maxsigma) {
            int idx = atomicAdd(out_count, 1);
            if (idx < n_samples) {
                for (int i = 0; i < K; ++i)
                    out[idx*K + i] = g[i];
            }
        }
    }
}
}
'''

kernel = cp.RawKernel(
    kernel_code,
    'sample_exp_tilted_dirichlet_kernel',
    options=('--std=c++11',)
)

def sample_exp_tilted_dirichlet_gpu(alpha, sigma, n_samples, rng):
    """
    GPU rejection sampler for exponentially tilted Dirichlet.

    f(x) prop prod x_i^(alpha_i-1) * exp(sigma * x)
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    K = alpha.size

    # envelope constant
    maxsigma = float(np.max(sigma))

    # GPU arrays
    alpha_d = cp.asarray(alpha)
    sigma_d = cp.asarray(sigma)
    out = cp.empty((n_samples, K), dtype=cp.float64)
    out_count = cp.zeros(1, dtype=cp.int32)

    block = 256
    grid = (4096,)

    seed = int(rng.integers(0, 2 ** 31 - 1).item())

    kernel(
        grid, (block,),
        (alpha_d, sigma_d, K, float(maxsigma), n_samples, seed, out, out_count)
    )

    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(out)