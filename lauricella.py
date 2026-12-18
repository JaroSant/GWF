import numpy as np
from scipy.special import gammaln

def lauricella_confluent(alpha, s, max_m=2000, rtol=1e-15, atol=1e-15, streak=3, use_longdouble=False):
    """
    Confluent Lauricella-like sum:
        S = sum_{m>=0} a_m / (theta)_m,
        a_m from A(t)=exp(sum_{j>=1} c_j t^j), c_j = (1/j) * sum_i alpha_i s_i^j.

    Stable for large |s| via exponential scaling: s_i -> s_i * exp(-tau), tau = log(max(1, max|s|)).
    Works for real alpha, s. Returns (S, m_used).

    Parameters
    ----------
    alpha, s : 1D arrays (length K)
    max_m    : max truncation order
    rtol, atol : relative / absolute stopping thresholds on |increment|
    streak   : stop after this many consecutive tiny increments
    use_longdouble : if True and platform supports it, compute in extended precision

    Notes
    -----
    Convergence at t=1 requires roughly max|s_i|<1 without scaling; with scaling we
    keep the recurrence bounded, but the *mathematical* series can still diverge if
    parameters are outside its domain. The routine will then not meet tolerances.
    """
    # dtype selection
    ftype = np.longdouble if use_longdouble else np.float64
    alpha = np.asarray(alpha, dtype=ftype)
    s     = np.asarray(s,     dtype=ftype)
    theta = ftype(np.sum(alpha))

    if theta <= 0:
        raise ValueError("sum(alpha) must be > 0")

    # Exponential scaling to keep powers bounded
    s_abs_max = float(np.max(np.abs(s))) if s.size else 0.0
    tau = ftype(np.log(max(1.0, s_abs_max)))  # >= 0
    s_tilde = s * np.exp(-tau)                # max|s_tilde| <= 1

    # Precompute d_j = sum_i alpha_i * (s_tilde_i)^j via a stable power recurrence
    # v_i^{(1)} = s_tilde_i; v <- v * s_tilde each step
    d = np.zeros(max_m + 1, dtype=ftype)  # d[0] unused; d[j] for j>=1
    if s.size:
        v = np.array(s_tilde, dtype=ftype)  # current powers s_tilde^j
        for j in range(1, max_m + 1):
            d[j] = alpha @ v
            v *= s_tilde  # update to s_tilde^(j+1)

    # Recurrence for scaled coefficients: a_sc[m] = a[m] * exp(-tau*m)
    a_sc = np.zeros(max_m + 1, dtype=ftype)
    a_sc[0] = ftype(1)

    # Sum with simple Kahan compensation
    S = ftype(1)
    csum = ftype(0)       # compensation
    log_poch = ftype(0)   # log (theta)_0
    tiny_hits = 0

    # Safety for floating warnings
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        for m in range(1, max_m + 1):
            # a_sc[m] = (1/m) * sum_{j=1..m} d[j] * a_sc[m-j]
            # (Note: d[j] already includes the factor j*c_j*exp(-tau*j))
            jm = np.arange(1, m + 1, dtype=ftype)
            # dot in ascending j; costs O(m) per m => O(max_m^2 / 2)
            a_sc[m] = (d[1:m+1] @ a_sc[m-1::-1]) / ftype(m)

            # update log (theta)_m
            log_poch += np.log(theta + (m - 1))

            # inc = a[m] / (theta)_m = a_sc[m] * exp(tau*m - log_poch)
            # compute in log-space to avoid overflow
            if a_sc[m] == 0:
                inc = ftype(0)
            else:
                sign = ftype(1) if a_sc[m] > 0 else ftype(-1)
                log_inc_mag = np.log(np.abs(a_sc[m])) + tau * m - log_poch
                # If log_inc_mag is very negative, exp underflows to 0 (fine).
                # If very positive, this will overflow -> return inf and fail tolerance.
                inc = sign * np.exp(log_inc_mag)

            # stopping rule: relative OR absolute (using compensated sum)
            S_new = S + (inc - csum)
            csum = (S_new - S) - (inc - csum)
            S = S_new

            if (np.abs(inc) <= atol) or (np.abs(inc) <= rtol * np.abs(S)):
                tiny_hits += 1
                if tiny_hits >= streak:
                    return float(S), m
            else:
                tiny_hits = 0

    return float(S), max_m