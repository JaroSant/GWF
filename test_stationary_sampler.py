import numpy as np
import matplotlib.pyplot as plt
from GWF import *
from lauricella import *
import matplotlib.tri as mtri
from scipy.stats import gaussian_kde, kstest
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from numpy.random import default_rng, SeedSequence

# Setting the seed for reproducibility
def make_rngs(seed: int):
    np.random.seed(seed)

    ss = SeedSequence(seed)

    rng = default_rng(ss.spawn(1)[0])

    return rng

def plot_and_test_stationary_2d(data, alpha, sigma, filename):
    """
    Sample from the stationary distribution, plot empirical vs theoretical
    density and CDF, and run a KS test.

    Parameters
    ----------
    alpha : array-like length 2
    sigma : array-like length 2
    n_sim : int
    rng : numpy Generator
    filename : str
        Output filename for the saved figure.
    """
    
    # grid for density
    x_vals = np.linspace(
        np.min(data[:, 0]),
        np.max(data[:, 0]),
        1001
    )

    # theoretical (unnormalized) density
    density = (
        np.exp(sigma[0] * x_vals)
        * x_vals ** (alpha[0] - 1.0)
        * (1.0 - x_vals) ** (alpha[1] - 1.0)
    )

    # normalize 
    density /= np.trapezoid(density, x_vals)

    # CDF from density
    emp_cdf = np.concatenate(([0.0], cumulative_trapezoid(density, x_vals)))
    F = interp1d(
        x_vals,
        emp_cdf,
        kind="linear",
        bounds_error=False,
        fill_value=(0.0, 1.0)
    )

    # KS test
    ks = kstest(data[:, 0], F)
    print("KS statistic:", ks.statistic)
    print("KS p-value :", ks.pvalue)

    # plotting
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))

    # left: density
    ax[0].hist(data[:, 0], bins=100, density=True)
    ax[0].plot(x_vals, density, lw=1.5)
    ax[0].set_title("Density")

    xs = np.sort(data[:, 0])
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax[1].plot(xs, ys, "--", label="Empirical")
    
    # right: CDF
    ax[1].plot(x_vals, emp_cdf, lw=1.5, label="Theoretical")
    ax[1].legend()
    ax[1].set_title("CDF")

    fig.suptitle(f"KS p-value: {ks.pvalue:.2f}")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close(fig)

    return ks


def simplex_to_cartesian(x):
    """
    Map points on the 2-simplex (x1,x2,x3), x_i>=0, sum x_i=1
    to 2D triangle with vertices (0,0), (1,0), (1/2, sqrt(3)/2).
    x: array shape (n,3).
    returns: array shape (n,2).
    """
    x = np.asarray(x, dtype=float)
    v1 = np.array([0.0, 0.0])
    v2 = np.array([1.0, 0.0])
    v3 = np.array([0.5, np.sqrt(3)/2.0])
    return (x[:, [0]] * v1 + x[:, [1]] * v2 + x[:, [2]] * v3)

# ---------- Density: exponentially tilted Dirichlet (unnormalized) ----------
def log_tilted_dirichlet_density(x, theta, s):
    """
    log f(x) = <s,x> + sum_i (theta_i - 1) * log x_i, for x on simplex.
    x: array (n,3)
    theta: array-like (3,)
    s: array-like (3,)
    Returns array (n,) of log-density values (unnormalized).
    Points with any x_i <= 0 get -inf.
    """
    x = np.asarray(x, dtype=float)
    theta = np.asarray(theta, dtype=float)
    s = np.asarray(s, dtype=float)
    # mask invalid points on the boundary/outside
    valid = np.all(x > 0, axis=1) & np.isclose(np.sum(x, axis=1), 1.0, atol=1e-12)
    out = np.full(x.shape[0], -np.inf, dtype=float)
    if np.any(valid):
        xv = x[valid]
        out[valid] = xv @ s + np.sum((theta - 1.0) * np.log(xv), axis=1)
    return out

# ---------- Contour plotting ----------
def make_simplex_grid(n_per_side=250):
    """
    Contour plotting function
    """
    g = np.linspace(0.0, 1.0, n_per_side)
    X1, X2 = np.meshgrid(g, g, indexing='ij')
    X3 = 1.0 - X1 - X2
    mask = (X1 >= 0) & (X2 >= 0) & (X3 >= 0)
    x_bary = np.stack([X1[mask], X2[mask], X3[mask]], axis=1)  # (N,3)
    P = simplex_to_cartesian(x_bary)                            # (N,2)
    tri = mtri.Triangulation(P[:,0], P[:,1])                    # reusable triangulation
    return x_bary, P, tri


def plot_tilted_vs_kde(theta, s, rng, samples=None,
                                  n_per_side=250, levels=10, bw_adjust=1.0,
                                  cmap="Reds", line_color="k",
                                  title_left="Tilted-Dirichlet theoretical contours",
                                  title_middle="KDE from samples",
                                  title_right="Theoretical contours and samples",
                                  fname=None, show_samples_on_middle=False, ksd_type="quad"):
    """
    Single figure with 3 panels in a row:
      [theory contours]  [KDE from samples]  [theory contours + samples]

    Parameters
    ----------
    theta, s : array-like length 3
        Parameters of the tilted-Dirichlet.
    samples : (N,3) array-like or None
        Samples on the simplex (rows >=0 and sum to 1). If None, the
        middle panel will be empty (but still plotted).
    n_per_side : int
        Grid resolution per barycentric axis for building the triangulation.
    levels : int or sequence
        Number of contour levels or explicit levels.
    bw_adjust : float
        Multiplier applied to gaussian_kde bandwidth (if you want to tweak).
    cmap : str
        Colormap for filled contours.
    line_color : str
        Colour for contour lines.
    fname : str or None
        If provided, save figure to this filename.
    show_samples_on_middle : bool
        If True, overlays sample scatter on middle (KDE) panel as well.
    ksd_type: str
        If "quad", use quadratic KSD, otherwise linear KSD
    """
    theta = np.asarray(theta, float)
    s = np.asarray(s, float)

    # --- Prepare samples and mapped points ---
    if samples is not None:
        samples = np.asarray(samples, float)
        samp_mask = (samples >= 0).all(axis=1) & np.isclose(samples.sum(axis=1), 1.0)
        samples = samples[samp_mask]
        Ps = simplex_to_cartesian(samples) if samples.size else np.zeros((0,2))
    else:
        samples = np.zeros((0,3))
        Ps = np.zeros((0,2))

    # --- Build a shared simplex grid & triangulation ---
    # If you already have make_simplex_grid helper, use it; otherwise construct here.
    try:
        x_bary, P_grid, tri = make_simplex_grid(n_per_side=n_per_side)
    except NameError:
        # fallback: build barycentric grid and triangulation (same logic used previously)
        g = np.linspace(0.0, 1.0, n_per_side)
        X1, X2 = np.meshgrid(g, g, indexing='ij')
        X3 = 1.0 - X1 - X2
        mask = (X1 >= 0) & (X2 >= 0) & (X3 >= 0)
        x_bary = np.stack([X1[mask], X2[mask], X3[mask]], axis=1)
        P_grid = simplex_to_cartesian(x_bary)
        Px, Py = P_grid[:,0], P_grid[:,1]
        tri = mtri.Triangulation(Px, Py)

    # --- Theoretical (scaled) density on grid points ---
    logf = log_tilted_dirichlet_density(x_bary, theta, s)
    if np.any(np.isfinite(logf)):
        logf_max = np.max(logf[np.isfinite(logf)])
    else:
        logf_max = 0.0
    Z_theory = np.exp(logf - logf_max)   # scaled to mitigate dynamic range

    # --- KDE evaluation on the same grid (map samples -> triangle coords) ---
    if Ps.shape[0] > 1:
        kde = gaussian_kde(Ps.T)
        # adjust bandwidth if desired:
        # kde.set_bandwidth(kde.factor * bw_adjust)  # older scipy versions allowed set_bandwidth
        try:
            kde_factor = kde.factor * float(bw_adjust)
            # Some scipy versions expose set_bandwidth; if not, we evaluate with scaled points:
            kde.set_bandwidth(kde_factor)
            Z_kde = kde(P_grid.T)
        except Exception:
            # fallback: produce kde using rescaled inputs (approx bandwidth adjust)
            Z_kde = kde(P_grid.T)
    else:
        # not enough samples -> KDE will be degenerate. make zeros.
        Z_kde = np.zeros(P_grid.shape[0], dtype=float)
    logZ_kde = np.log(Z_kde)
    if np.any(np.isfinite(logZ_kde)):
        logZ_kde_max = np.max(logZ_kde[np.isfinite(logZ_kde)])
    else:
        logZ_kde_max = 0.0
    Z_kde = np.exp(logZ_kde - logZ_kde_max)

    # --- Figure and axes ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    # triangle outline coordinates (equilateral)
    tri_xy = np.array([[0.0, 0.0],
                       [1.0, 0.0],
                       [0.5, np.sqrt(3)/2.0],
                       [0.0, 0.0]])

    # ---- Left: theory only ----
    ax = axes[0]
    cf1 = ax.tricontourf(tri, Z_theory, levels=levels, cmap=cmap)
    ax.tricontour(tri, Z_theory, levels=levels, colors=line_color, linewidths=0.6)
    ax.plot(tri_xy[:,0], tri_xy[:,1], color="0.25", lw=1.4)
    ax.set_title("Theoretical contours", fontsize=16)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3)/2 + 0.05)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)

    cbar = fig.colorbar(
        cf1,
        ax=axes[0],
        shrink=0.85,
        pad=0.04
    )

    # ---- Right: KDE from samples ----
    ax = axes[1]
    cf2 = ax.tricontourf(tri, Z_kde, levels=levels, cmap=cmap)
    ax.tricontour(tri, Z_kde, levels=levels, colors=line_color, linewidths=0.6)
    ax.plot(tri_xy[:,0], tri_xy[:,1], color="0.25", lw=1.4)
    ax.set_title("Empirical contours", fontsize=16)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3)/2 + 0.05)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    
    if show_samples_on_middle and Ps.size:
        ax.scatter(Ps[:,0], Ps[:,1], s=10, c="k", alpha=0.35, edgecolors="none")

    fig.supxlabel(r"$u$", fontsize=16)
    fig.supylabel(r"$v$", fontsize=16)

    # Run KSD test
    if ksd_type == "quad" and np.shape(samples)[0] <= 10000:
        res = ksd_rbf_tilted_dirichlet_blockwise(samples, alpha, s, rng)
    else:
        res = ksd_rbf_tilted_dirichlet_linear(samples, alpha, s, rng)
    
    fig.suptitle("KSD test p-value = {:.2f}".format(res['pval']), fontsize=18)

    if fname:
        plt.savefig(fname, dpi=200)
    return fig, axes

def ksd_rbf_tilted_dirichlet_blockwise(samples, alpha, s, rng, n_boot=199, block=512, bandwidth=None):
    """
    Exact quadratic KSD^2 with blockwise accumulation.
    Memory ~ O(block^2); Time ~ O(n^2). Use for n up to a few thousand.
    Returns {"ksd2": ..., "pval": ..., "bw": ...}.
    """
    X = np.asarray(samples, float)
    n, K = X.shape
    Y = X[:, :K-1]
    if bandwidth is None:
        bw = _median_bandwidth(Y, rng)
    else:
        bw = float(bandwidth)
    bw2 = bw*bw

    S = _score_tilted_dirichlet_freecoords(Y, alpha, s)  # (n,d)

    # Pre-generate wild bootstrap weights per sample
    #W = rng.standard_normal(size=(n_boot, n))
    W = rng.choice([-1., 1.], size=(n_boot, n))

    ksd2_sum = 0.0
    boot_sum = np.zeros(n_boot)

    # iterate over blocks (I,J)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        Yi = Y[i0:i1]; Si = S[i0:i1]
        wi = W[:, i0:i1]  # (B,) per bootstrap

        for j0 in range(0, n, block):
            j1 = min(n, j0 + block)
            Yj = Y[j0:j1]; Sj = S[j0:j1]
            wj = W[:, j0:j1]

            # pairwise diffs for this block
            diff = Yi[:, None, :] - Yj[None, :, :]          # (Bi,Bj,d)
            D2   = np.sum(diff**2, axis=2)                  # (Bi,Bj)
            Kxy  = np.exp(-D2 / (2*bw2))                    # (Bi,Bj)
            # grads of kernel
            Gx = -(diff / bw2) * Kxy[..., None]             # (Bi,Bj,d)
            Gy = -Gx

            # h-block
            sxi_sxj = Si @ Sj.T                              # (Bi,Bj)
            sxi_dot_Gy = np.einsum('id,ijd->ij', Si, Gy)
            sxj_dot_Gx = np.einsum('jd,ijd->ij', Sj, Gx)
            d = Y.shape[1]
            trH = Kxy * (d/bw2 - D2/(bw2*bw2))
            Hblk = sxi_sxj * Kxy + sxi_dot_Gy + sxj_dot_Gx + trH

            # zero diagonal if this is a diagonal block
            if i0 == j0:
                np.fill_diagonal(Hblk, 0.0)

            Bi, Bj = Hblk.shape
            ksd2_sum += Hblk.sum()

            # wild bootstrap quadratic forms: w^T Hblk w
            # accumulate per replicate without storing H
            boot_sum += np.einsum('rb,bc,rc->r', wi, Hblk, wj)

    ksd2 = float(ksd2_sum / (n * n) / Y.shape[1])
    boot = boot_sum / (n * n) / Y.shape[1]
    pval = float((np.sum(boot >= ksd2) + 1) / (len(boot) + 1))
    return {"ksd2": ksd2, "pval": pval, "bw": bw}

def _score_tilted_dirichlet_freecoords(y, alpha, s, eps=1e-8):
    """
    Score ∇_y log p in free coords y=x_{1:K-1}, with x_K=1-sum(y).
    p(x) ∝ exp(s^T x) ∏ x_i^{alpha_i-1} on the simplex.
    y: (n, d) with d=K-1. Returns (n, d).
    """
    y = np.asarray(y, float)
    n, d = y.shape
    K = d + 1
    alpha = np.asarray(alpha, float).reshape(-1)
    s     = np.asarray(s, float).reshape(-1)

    y  = np.clip(y, eps, 1.0 - eps)
    xK = 1.0 - y.sum(axis=1, keepdims=True)
    xK = np.clip(xK, eps, 1.0)

    term_lin  = (s[:d] - s[K-1]).reshape(1, d)
    term_logy = (alpha[:d] - 1.0).reshape(1, d) / y
    term_logk = (alpha[K-1] - 1.0) / xK
    return term_lin + term_logy - term_logk  # (n,d)

def _median_bandwidth(Y, rng, max_sub=2000, scale_by_dim=True):
    """RBF bandwidth via median heuristic on a subsample of rows of Y."""
    m = len(Y)
    idx = rng.choice(m, size=min(m, max_sub), replace=False)
    Z = Y[idx]
    D2 = np.sum((Z[:,None,:]-Z[None,:,:])**2, axis=2)
    med = np.median(D2[np.triu_indices_from(D2, 1)])
    bw = np.sqrt(0.5 * max(med, 1e-12))
    if scale_by_dim:
        d = Y.shape[1]
        bw = bw / max(1.0, np.sqrt(d))   # divide by sqrt(d)
    return bw

def ksd_rbf_tilted_dirichlet_linear(samples, alpha, s, rng, n_boot=499, bandwidth=None):
    """
    Linear-time KSD^2 with random pairing (one-sample test).
    Memory: O(n); Time: O(n). Suitable for n~1e4+.

    Returns dict with {"ksd2": ..., "pval": ..., "bw": ...}.
    """
    X = np.asarray(samples, float)
    n, K = X.shape
    Y = X[:, :K-1]  # free coordinates
    if bandwidth is None:
        bw = _median_bandwidth(Y, rng=rng)
    else:
        bw = float(bandwidth)
    bw2 = bw*bw

    # scores
    S = _score_tilted_dirichlet_freecoords(Y, alpha, s)  # (n,d)

    # random pairing
    idx = rng.permutation(n)
    if n % 2 == 1:
        idx = idx[:-1]
    m = len(idx)//2
    I = idx[0::2]; J = idx[1::2]

    # compute h over pairs
    h_vals = np.empty(m, float)
    for t in range(m):
        i, j = I[t], J[t]
        h_vals[t] = _h_pair(Y[i], Y[j], S[i], S[j], bw2)

    ksd2 = float(np.mean(h_vals))  # linear-time estimator of KSD^2

    # Wild bootstrap on pairs (Rademacher multipliers) for p-value
    # Under H0, E[h]=0; the bootstrap approximates the null fluctuation.
    eps = rng.choice([-1.0, 1.0], size=(n_boot, m))
    boot_stats = (eps * h_vals).mean(axis=1)
    pval = float((np.sum(boot_stats >= ksd2) + 1) / (n_boot + 1))

    return {"ksd2": ksd2, "pval": pval, "bw": bw}

def _h_pair(x, y, sx, sy, bw2):
    """
    Stein kernel h(x,y) for RBF with bandwidth^2=bw2 in d dims.
    x,y: (d,), sx,sy: scores (d,). Returns scalar.
    """
    diff = x - y
    r2   = diff @ diff
    k    = np.exp(-r2/(2*bw2))
    # ∇_x k = -k * diff / bw2 ; ∇_y k = +k * diff / bw2
    sxi_dot_sxj_k = (sx @ sy) * k
    sxi_dot_Gy    = (sx @ (+k*diff/bw2))
    sxj_dot_Gx    = (sy @ (-k*diff/bw2))
    d = x.shape[0]
    trH           = k * (d/bw2 - r2/(bw2*bw2))
    return sxi_dot_sxj_k + sxi_dot_Gy + sxj_dot_Gx + trH

def generate_higher_samples(Ks, alphas, sigmas, n_traj, rng):
    out = []
    for (K, alpha, s) in zip(Ks, alphas, sigmas):
        alpha = np.array(alpha)
        s = np.array(s)
        out.append(sample_stationary(alpha, s, n_traj, rng))
    return out

def test_higher_dimensions(samples, Ks, alphas, sigmas, rng, ksd_type):
    out = []
    for (sample, K, alpha, s) in zip(samples, Ks, alphas, sigmas):
        sample = np.array(sample)
        alpha = np.array(alpha)
        s = np.array(s)
        if ksd_type == "quad" and np.shape(sample)[0] <= 10000:
            res = ksd_rbf_tilted_dirichlet_blockwise(sample, alpha, s, rng)
        else:
            res = ksd_rbf_tilted_dirichlet_linear(sample, alpha, s, rng)
        out.append(res)
    return out

def print_higher_dim_results(results, Ks, alphas, sigmas):
    header = (
        f"{'K':>4} | "
        f"{'alpha':<20} | "
        f"{'sigma':<20} | "
        f"{'KSD^2':>12} | "
        f"{'p-value':>8}"
    )
    print(header)
    print("-" * len(header))

    for res, K, alpha, sigma in zip(results, Ks, alphas, sigmas):
        alpha_str = "(" + ", ".join(f"{a:.3g}" for a in alpha) + ")"
        sigma_str = "(" + ", ".join(f"{s:.3g}" for s in sigma) + ")"

        print(
            f"{K:4d} | "
            f"{alpha_str:<20} | "
            f"{sigma_str:<20} | "
            f"{res['ksd2']:12.4e} | "
            f"{res['pval']:8.3f}"
        )

if __name__ == '__main__':
    seed = 42
    rng = make_rngs(seed)
    # Start with simple 1D case when K=2, where we can compare easily visually plus with KS test
    K = 2
    n_sim = int(10000)
    sigma = np.array([10., 0.])
    alpha = np.array([2., 5.])
    
    data = sample_stationary(alpha, sigma, n_sim, rng)
    plot_and_test_stationary_2d(data, alpha, sigma, "stationary_2d.pdf")    

    # And now consider K=3 case
    K = 3
    sigma = np.array([10., 0., 2.])
    alpha = np.array([2., 5., 3.])
    data = sample_stationary(alpha, sigma, n_sim, rng)
    plot_tilted_vs_kde(alpha, sigma, rng, data, fname="stationary_K3.pdf")

    # For higher dimensions we just check p-values for the KSD test
    Ks = np.array([4, 5, 10, 20], dtype=int)
    start_xs = [[0.1, 0.2, 0.3, 0.3], [0.5, 0.2, 0.1, 0.1, 0.1], 0.1 * np.ones(10), 0.05*np.ones(20)]
    sigmas = [[4., 3., 6., 0.], [10., 0., 2., 5., 1.], np.insert(rng.uniform(0.01, 50., 9), rng.integers(0, 10), 0.0), np.insert(rng.uniform(0.01, 50., 19), rng.integers(0, 20), 0.0)]
    alphas = [[1.5, 2., 1.8, 4.], [2., 5., 3., 6.5, 1.7], rng.uniform(1.2, 10., 10), rng.uniform(1.2, 10., 20)]
    samples = generate_higher_samples(Ks, alphas, sigmas, n_sim, rng)
    KSD_stats = test_higher_dimensions(samples, Ks, alphas, sigmas, rng, "quad")
    print("KSD-test output in higher dimensions")
    print_higher_dim_results(KSD_stats, Ks, alphas, sigmas)