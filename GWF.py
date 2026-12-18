from MC_gillespie_GPU import *
import numpy as np
import cupy as cp
from scipy.special import hyp1f1, gammaln, lambertw
from collections import defaultdict

#### Functions to sample from the stationary distribution of the non-neutral WF diffusion

def _logsum_exp(arr):
    """stable log-sum-exp for 1D numpy array"""
    a = np.asarray(arr, dtype=float)
    m = np.max(a)
    if not np.isfinite(m):
        return -np.inf
    s = np.sum(np.exp(a - m))
    return m + np.log(s)

def compute_a_sequence(alpha, s, max_m=2000, use_longdouble=False):
    """
    Compute a_m sequence (unscaled a_m) for m=0..max_m using the same recurrence
    used inside lauricella_confluent. Return (a, tau) where a[m] = a_m
    and tau is the exponential scaling used (log(max|s|)).
    Uses dtype float64 by default; can use longdouble.
    """
    ftype = np.longdouble if use_longdouble else np.float64
    alpha = np.asarray(alpha, dtype=ftype)
    s = np.asarray(s, dtype=ftype)
    theta = float(np.sum(alpha))

    # scaling
    s_abs_max = float(np.max(np.abs(s))) if s.size else 0.0
    tau = float(np.log(max(1.0, s_abs_max)))
    s_tilde = s * np.exp(-tau)

    # precompute d[j] = sum_i alpha_i * s_tilde_i^j  for j>=1
    max_m = int(max_m)
    d = np.zeros(max_m+1, dtype=ftype)
    if s.size:
        v = s_tilde.astype(ftype).copy()   # s_tilde^1
        for j in range(1, max_m+1):
            d[j] = np.dot(alpha, v)
            v *= s_tilde

    # recurrence for scaled a_sc[m] = a[m]*exp(-tau*m)
    a_sc = np.zeros(max_m+1, dtype=ftype)
    a_sc[0] = ftype(1.0)
    for m in range(1, max_m+1):
        # a_sc[m] = (1/m) * sum_{j=1..m} d[j] * a_sc[m-j]
        a_sc[m] = (d[1:m+1] @ a_sc[m-1::-1]) / ftype(m)

    # recover a_m from a_sc: a[m] = a_sc[m] * exp(tau*m)
    # but it may overflow for large tau*m -> we'll return a_sc and tau
    # caller can use log(a_m) = log(a_sc[m]) + tau*m if needed.
    return np.asarray(a_sc, dtype=float), float(tau), float(theta)

def sample_m_from_am_over_poch_vec(a_sc, tau, theta, n_sim, rng, max_m=None):
    """
    Vectorised version of sample_m_from_am_over_poch.

    Computes p(m) ∝ a[m] / (theta)_m in log-space and samples m.
    """
    a_sc = np.asarray(a_sc, dtype=float)

    if max_m is None:
        max_m = len(a_sc) - 1
    max_m = min(max_m, len(a_sc) - 1)

    m_idx = np.arange(max_m + 1)

    # log a[m] = log(a_sc[m]) + tau * m
    with np.errstate(divide="ignore", invalid="ignore"):
        log_a = np.where(
            a_sc[:max_m + 1] > 0.0,
            np.log(a_sc[:max_m + 1]) + tau * m_idx,
            -np.inf
        )

    # log pochhammer: log((theta)_m)
    # logpoch[0] = 0
    logpoch = np.zeros(max_m + 1, dtype=float)
    if max_m > 0:
        logpoch[1:] = np.cumsum(np.log(theta + np.arange(max_m)))

    # unnormalised log pmf
    log_p = log_a - logpoch

    finite = np.isfinite(log_p)
    if not np.any(finite):
        raise ValueError("All p(m) became non-finite; increase precision or reduce max_m")

    # log-sum-exp normalisation
    L = np.max(log_p[finite])
    probs = np.exp(log_p - L)
    probs[~finite] = 0.0
    probs /= probs.sum()

    ms = rng.choice(m_idx, size=n_sim, p=probs)
    return ms, probs

def build_dp_tables(alpha, sigma, m):
    K = len(alpha)
    ks = np.arange(m+1)

    log_w = np.empty((K, m+1))
    log_fact = gammaln(ks + 1)
    for i in range(K):
        log_poch = gammaln(alpha[i] + ks) - gammaln(alpha[i])
        if sigma[i] == 0.0:
            # Only k==0 allowed: log_s[0]=0, others -inf
            log_s = np.full_like(ks, -np.inf, dtype=float)
            log_s[0] = 0.0
        else:
            # usual case
            log_s = ks * np.log(sigma[i])
        log_w[i] = log_poch + log_s - log_fact

    dp_suf = np.full((K+1, m+1), -np.inf)
    dp_suf[K, 0] = 0.0
    for i in range(K-1, -1, -1):
        for t in range(m+1):
            dp_suf[i, t] = _logsum_exp(
                dp_suf[i+1, :t+1] + log_w[i, t-np.arange(t+1)]
            )

    return log_w, dp_suf

def sample_ks_given_ms(log_w, dp_suf, m, n_sim, rng):
    K = log_w.shape[0]
    ks_out = np.zeros((n_sim, K), dtype=int)

    for j in range(n_sim):
        rem = m
        for i in range(K):
            if i == K-1:
                ks_out[j, i] = rem
                break

            logp = np.array([
                log_w[i, r] + dp_suf[i+1, rem-r]
                for r in range(rem+1)
            ])
            logp -= logp.max()
            p = np.exp(logp)
            p /= p.sum()

            r = rng.choice(rem+1, p=p)
            ks_out[j, i] = r
            rem -= r

    return ks_out

def sample_ks_vec(alpha, sigma, n_sim, rng, max_m=50):
    a_sc, tau, theta = compute_a_sequence(alpha, sigma, max_m=max_m)
    ms, probs = sample_m_from_am_over_poch_vec(a_sc, tau, theta, n_sim, rng, max_m=None)
    groups = defaultdict(list)
    for i, m in enumerate(ms):
        groups[m].append(i)

    DP_CACHE = {}

    def get_dp_for_m(m):
        if m not in DP_CACHE:
            DP_CACHE[m] = build_dp_tables(alpha, sigma, m)
        return DP_CACHE[m]
    
    indices = np.zeros((n_sim, len(alpha)), dtype=int)
    for m, idxs in groups.items():
        log_w, dp_suf = get_dp_for_m(m)
        ks = sample_ks_given_ms(log_w, dp_suf, m, len(idxs), rng)
        indices[idxs, :] = ks

    return indices

def choose_max_m_from_bound(sigma, tol=1e-8):
    """
    Choose M_max so that

        2 exp(S) (e S / (M_max + 1))^(M_max + 1) <= tol,

    where S = sum_i sigma_i, assuming sigma_i are nonnegative selection
    coefficients after the usual shift.
    """
    if tol <= 0.0:
        raise ValueError("tol must be positive.")

    sigma = np.asarray(sigma, dtype=float)
    S = float(np.sum(sigma))

    if S <= 0.0:
        return 0

    B = np.log(2.0) + S - np.log(tol)
    x = B / (np.e * S)
    n = B / lambertw(x).real

    return max(0, int(np.ceil(n)) - 1)

def sample_stationary(alpha, sigma, n_sim, rng):
    """
    Vectorised function to return draws from the stationary distribution
    Parameters:
    alpha: The mutation parameters
    sigma: The selection parameters
    n_sim: The number of desired samples
    rng: The randomness generator, for reproducibility
    max_m: The maximum value of m considered
    """
    max_m = choose_max_m_from_bound(sigma)
    ks = sample_ks_vec(alpha, sigma, n_sim, rng, max_m=max_m)
    g = rng.gamma(shape=(ks+alpha), scale=1.0)          # (N, K)
    return g / g.sum(axis=1, keepdims=True)

#### Functions to sample from the law of the non-neutral WF diffusion

def sample_nonneutral_diffusion(alpha, sigma, n_sim, start_x, sample_time, n_Gillespie_replicates, Gillespie_popsize, cupy_rng, rng, threshold=0.1):
    '''
    Function to generate non-neutral draws by making use of the B&D dual
    Parameters:
    - alpha: The mutation parameters
    - sigma: The value of the selection coefficients
    - n_sim: The number of desired trajectories
    - start_x: The starting point for the diffusion
    - sample_time: The time at which the diffusion should be sampled
    - n_Gillespie_replicates: The number of replicates to use within the Gillespie algorithm
    - Gillespie_popsize: The population size to use within the Gillespie algorithm
    - cupy_rng: The GPU randomness generator
    - rng: The CPU randomness generator

    Returns:
    - y: The desired sample draws
    '''
    if sample_time > threshold:
        init_pop = cp.array(start_x * Gillespie_popsize, dtype=cp.int32)
        Gillespie_samples = Gillespie_kernel_gpu_parallel(n_Gillespie_replicates, init_pop, sigma, alpha, sample_time, cupy_rng).get()
        indices, probabilities = np.unique(Gillespie_samples, return_counts=True, axis=0)
        probabilities = probabilities.astype(float) / float(n_Gillespie_replicates)
        indices = indices[rng.choice(np.arange(len(probabilities)), p=probabilities, size=n_sim)]
    else:
        tildes = np.dot(sigma, start_x)
        theta = np.sum(alpha)
        S = np.dot(sigma, alpha)
        rpl = 0.5 * ((tildes - theta + 1.) + np.sqrt(((tildes - theta + 1.) ** 2) + 4.*S))
        rmi = 0.5 * ((tildes - theta + 1.) - np.sqrt(((tildes - theta + 1.) ** 2) + 4.*S))
        v = (rpl - (rmi * np.exp(-0.5 * sample_time * (rpl - rmi)))) / (1. - np.exp(-0.5 * sample_time * (rpl - rmi)))
        N = np.maximum(0, np.floor(v + np.sqrt(v/3) * rng.normal(size=n_sim))).astype(int)
        p = start_x * (np.ones_like(start_x) + (sigma - tildes) * 0.5 * sample_time)
        indices = rng.multinomial(N, p)
    g = rng.gamma(shape=(indices+alpha), scale=1.0)          # (N, K)
    return g / g.sum(axis=1, keepdims=True)