from GWF import *
from lauricella import *
import EWF_pybind as EWF
from scipy.stats import gaussian_kde, ks_2samp, kstest
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.special import beta
import matplotlib.pyplot as plt
from hyppo.ksample import MMD
import numpy as np
import matplotlib.tri as mtri
from numpy.random import default_rng, SeedSequence

# Setting the seed for reproducibility
def make_rngs(seed: int):
    np.random.seed(seed)
    cp.random.seed(seed)

    ss = SeedSequence(seed)

    rng_cpu = default_rng(ss.spawn(1)[0])
    rng_gpu = cp.random.default_rng(ss.spawn(1)[0])

    return rng_cpu, rng_gpu

def ecdf(data):
    """Return sorted data and empirical cdf values (0..1)."""
    n = data.size
    sorted_data = np.sort(data)
    y = np.arange(1, n+1) / n
    return sorted_data, y

def plot_compare(EWF_data, GAMM_data, sigma, sample_time, fname="compare_samples.png", bins=100, kde_bw_method=None):
    """
    Compare EWF output to gamma duality output

    x, y : 1D numpy arrays of samples
    kde_bw_method : passed to gaussian_kde (None uses default scott)
    """
    x = np.asarray(EWF_data).ravel()
    y = np.asarray(GAMM_data).ravel()
    assert x.size >= 2 and y.size >= 2

    # Compute global grid for KDEs and hist ranges
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    grid = np.linspace(lo - pad, hi + pad, 1024)

    # KDEs
    kde_x = gaussian_kde(x, bw_method=kde_bw_method)
    kde_y = gaussian_kde(y, bw_method=kde_bw_method)
    kde_x_vals = kde_x(grid)
    kde_y_vals = kde_y(grid)

    # ECDFs
    xs_s, xs_cdf = ecdf(x)
    ys_s, ys_cdf = ecdf(y)

    # KS test
    ks_stat, pval = ks_2samp(x, y)

    # Start plotting
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True)

    # KDEs and KS p-value in title
    ax = axes[0]
    ax.fill_between(grid, kde_x_vals, color='C0', alpha=0.25)
    ax.fill_between(grid, kde_y_vals, color='C1', alpha=0.25)
    ax.plot(grid, kde_x_vals, color='C0', lw=2)
    ax.plot(grid, kde_y_vals, color='C1', lw=2)
    ax.set_ylabel('Density', fontsize=16)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(alpha=0.25)
    ax.legend(['EWF KDE', 'Gamma KDE'], loc='upper left', fontsize='small')

    ax.set_title(f"KS test p-val = {pval:.2f}")

    # ECDFs
    ax = axes[1]
    ax.step(xs_s, xs_cdf, where='post', color='C0', lw=1.8, label='EWF ECDF')
    ax.step(ys_s, ys_cdf, where='post', color='C1', lw=1.8, label='Gamma ECDF')
    ax.set_ylabel('ECDF', fontsize=16)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.legend(loc='lower right', fontsize='small')
    ax.grid(alpha=0.25)
    ax.set_title(r"$\sigma = $" + str(sigma))

    if sample_time == 0.01:
        fig.supxlabel(f'(a) $t = 0.01$', fontsize=16)
    elif sample_time == 0.05:
        fig.supxlabel(f'(b) $t = 0.05$', fontsize=16)
    elif sample_time == 0.25:
        fig.supxlabel(f'(c) $t = 0.25$', fontsize=16)
    elif sample_time == 0.5:
        fig.supxlabel(f'(d) $t = 0.5$', fontsize=16)
    plt.tight_layout()
    fig.savefig(fname)
    plt.close(fig)

def plot_compare_stationary(Gamma_data, exact_data, alpha, sigma,
                            fname="diffusion_stationary.png",
                            bins=100):
    """
    Compare empirical samples from diffusion and exact sampler to stationary Wright--Fisher density.

    Gamma_data : array-like, shape (n, >=1)
        Samples (uses first column)
    exact_data : array-like, shape (n, >=1)
        Samples (uses first column)
    alpha : list or array-like
        Dirichlet parameters
    sigma : list or array-like
        Selection parameters
    """

    x = np.asarray(Gamma_data[:, 0]).ravel()
    assert x.size >= 2

    y = np.asarray(exact_data[:, 0]).ravel()
    assert y.size >= 2

    # Grid for density and CDF
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    x_vals = np.linspace(lo, hi, 1001)

    # Theoretical stationary density
    density = (
        np.exp(sigma[0] * x_vals)
        * x_vals ** (alpha[0][0] - 1.0)
        * (1.0 - x_vals) ** (alpha[0][1] - 1.0)
        / (lauricella_confluent(alpha[0], sigma)[0]
           * beta(alpha[0][0], alpha[0][1]))
    )

    # Normalize
    density /= np.trapezoid(density, x_vals)

    # Theoretical CDF 
    cdf_vals = np.concatenate(([0.0], cumulative_trapezoid(density, x_vals)))

    F = interp1d(
        x_vals,
        cdf_vals,
        kind="linear",
        bounds_error=False,
        fill_value=(0.0, 1.0),
    )

    # One-sample KS test
    ks_gamma = kstest(x, F)
    ks_exact = kstest(y, F)

    # Empirical ECDF
    xs_s, xs_cdf = ecdf(x)
    ys_s, ys_cdf = ecdf(y)

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True)

    # Density comparison
    ax = axes[0]
    ax.hist(x, bins=bins, density=True, color="C0", alpha=0.75)
    ax.plot(x_vals, density, color="C2", lw=2)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_xlabel("x", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(alpha=0.25)
    ax.legend(["Theoretical", "t=50"], fontsize="small")
    ax.set_title(f"KS p-value = {ks_gamma.pvalue:.2f}")

    # ECDF comparison
    ax = axes[1]
    ax.hist(y, bins=bins, density=True, color="C1", alpha=0.75)
    ax.plot(x_vals, density, color="C2", lw=2)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_xlabel("x", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(alpha=0.25)
    ax.legend(["Theoretical", "Stationary"], fontsize="small")
    ax.set_title(f"KS p-value = {ks_exact.pvalue:.2f}")

    # ECDF comparison
    ax = axes[2]
    ax.plot(x_vals, cdf_vals, color="C2", lw=2, label="Theoretical CDF")
    ax.step(xs_s, xs_cdf, where="post", color="C0", alpha=0.75, lw=1.8, label="t=50 CDF")
    ax.step(ys_s, ys_cdf, where="post", color="C1", alpha=0.75, lw=1.8, label="Stationary CDF")
    ax.set_ylabel("CDF", fontsize=14)
    ax.set_xlabel("x", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")

    plt.tight_layout()
    fig.savefig(fname)
    plt.close(fig)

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


def plot_tilted_vs_kde(theta, s, rng, samples=None, exact_samples=None,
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
    exact_samples : (N,3) array-like or None
        Samples on the simplex (rows >=0 and sum to 1). If None, the
        right panel will be empty (but still plotted).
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

    if exact_samples is not None:
        exact_samples = np.asarray(exact_samples, float)
        exact_samp_mask = (exact_samples >= 0).all(axis=1) & np.isclose(exact_samples.sum(axis=1), 1.0)
        exact_samples = exact_samples[exact_samp_mask]
        Ps_exact = simplex_to_cartesian(exact_samples) if exact_samples.size else np.zeros((0,2))
    else:
        exact_samples = np.zeros((0,3))
        Ps_exact = np.zeros((0,2))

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

    if Ps_exact.shape[0] > 1:
        kde_exact = gaussian_kde(Ps_exact.T)
        # adjust bandwidth if desired:
        # kde.set_bandwidth(kde.factor * bw_adjust)  # older scipy versions allowed set_bandwidth
        try:
            kde_exact_factor = kde_exact.factor * float(bw_adjust)
            # Some scipy versions expose set_bandwidth; if not, we evaluate with scaled points:
            kde_exact.set_bandwidth(kde_exact_factor)
            Z_exact_kde = kde_exact(P_grid.T)
        except Exception:
            # fallback: produce kde using rescaled inputs (approx bandwidth adjust)
            Z_exact_kde = kde_exact(P_grid.T)
    else:
        # not enough samples -> KDE will be degenerate. make zeros.
        Z_exact_kde = np.zeros(P_grid.shape[0], dtype=float)
    logZ_exact_kde = np.log(Z_exact_kde)
    if np.any(np.isfinite(logZ_exact_kde)):
        logZ_exact_kde_max = np.max(logZ_exact_kde[np.isfinite(logZ_exact_kde)])
    else:
        logZ_exact_kde_max = 0.0
    Z_exact_kde = np.exp(logZ_exact_kde - logZ_exact_kde_max)

    # --- Figure and axes ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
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
    ax.set_xlabel("(a)", fontsize=14)

    # Run KSD test
    if ksd_type == "quad" and np.shape(samples)[0] <= 10000:
        res = ksd_rbf_tilted_dirichlet_blockwise(samples, alpha, s, rng)
        res_exact = ksd_rbf_tilted_dirichlet_blockwise(exact_samples, alpha, s, rng)
    else:
        res = ksd_rbf_tilted_dirichlet_linear(samples, alpha, s, rng)
        res_exact = ksd_rbf_tilted_dirichlet_linear(exact_samples, alpha, s, rng)

    # ---- Middle: KDE from samples ----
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
    ax.set_title("KSD test p-value = {:.2f}".format(res['pval']), fontsize=18)
    ax.set_xlabel("(b)", fontsize=14)
    
    if show_samples_on_middle and Ps.size:
        subsampled_indices = rng.integers(0,len(Ps[:, 0])-1, int(0.1*len(samples[:, 0])))
        ax.scatter(Ps[subsampled_indices,0], Ps[subsampled_indices,1], s=20, c="k", alpha=0.35, edgecolors="none")

    # ---- Right: KDE from exact samples ----
    ax = axes[2]
    cf3 = ax.tricontourf(tri, Z_exact_kde, levels=levels, cmap=cmap)
    ax.tricontour(tri, Z_exact_kde, levels=levels, colors=line_color, linewidths=0.6)
    ax.plot(tri_xy[:,0], tri_xy[:,1], color="0.25", lw=1.4)
    ax.set_title("Empirical contours", fontsize=16)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3)/2 + 0.05)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_title("KSD test p-value = {:.2f}".format(res_exact['pval']), fontsize=18)
    ax.set_xlabel("(c)", fontsize=14)
    
    if show_samples_on_middle and Ps_exact.size:
        subsampled_indices = rng.integers(0,len(Ps_exact[:, 0])-1, int(0.1*len(exact_samples[:, 0])))
        ax.scatter(Ps_exact[subsampled_indices,0], Ps_exact[subsampled_indices,1], s=20, c="k", alpha=0.35, edgecolors="none")

    cbar = fig.colorbar(
        cf3,
        ax=axes[2],
        shrink=0.85,
        pad=0.04
    )

    #fig.supxlabel(r"$u$", fontsize=16)
    #fig.supylabel(r"$v$", fontsize=16)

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

def generate_higher_samples(Ks, alphas, sigmas, n_traj, start_xs, sample_time, n_Gillespie_replicates, Gillespie_popsize, rng_gpu, rng_cpu):
    out, out_exact = [], []
    for (K, alpha, s, start_x) in zip(Ks, alphas, sigmas, start_xs):
        alpha = np.array(alpha)
        s = np.array(s)
        start_x = np.array(start_x)
        out.append(sample_nonneutral_diffusion(alpha, s, n_traj, start_x, sample_time, n_Gillespie_replicates, Gillespie_popsize, rng_gpu, rng_cpu))
        out_exact.append(sample_stationary(alpha, s, n_sim, rng_cpu))
    return out, out_exact

def test_higher_dimensions(samples, exact_samples, Ks, alphas, sigmas, rng, ksd_type):
    out, out_exact = [], []
    for (sample, exact_sample, K, alpha, s) in zip(samples, exact_samples, Ks, alphas, sigmas):
        sample = np.array(sample)
        exact_sample = np.array(exact_sample)
        alpha = np.array(alpha)
        s = np.array(s)
        if ksd_type == "quad" and np.shape(sample)[0] <= 10000:
            res = ksd_rbf_tilted_dirichlet_blockwise(sample, alpha, s, rng)
            res_exact = ksd_rbf_tilted_dirichlet_blockwise(exact_sample, alpha, s, rng)
        else:
            res = ksd_rbf_tilted_dirichlet_linear(sample, alpha, s, rng)
            res_exact = ksd_rbf_tilted_dirichlet_linear(exact_sample, alpha, s, rng)
        out.append(res)
        out_exact.append(res_exact)
    return out, out_exact

def print_higher_dim_results(results, exact_results, Ks, alphas, sigmas):
    # Column widths (must match body formatting)
    w_K = 4
    w_alpha = 20
    w_sigma = 20
    w_val = 12
    w_p = 8

    # ---- First header line (merged labels) ----
    first_line = (
        f"{'':>{w_K}} | "
        f"{'':<{w_alpha}} | "
        f"{'':<{w_sigma}} | "
        f"{'Samples':^{w_val + 3 + w_p}} | "
        f"{'Exact samples':^{w_val + 3 + w_p}}"
    )

    # ---- Second header line (actual column names) ----
    second_line = (
        f"{'K':>{w_K}} | "
        f"{'alpha':<{w_alpha}} | "
        f"{'sigma':<{w_sigma}} | "
        f"{'KSD^2':>{w_val}} | "
        f"{'p-val':>{w_p}} | "
        f"{'KSD^2':>{w_val}} | "
        f"{'p-val':>{w_p}}"
    )

    print(first_line)
    print(second_line)
    print("-" * len(second_line))

    for res, res_exact, K, alpha, sigma in zip(results, exact_results, Ks, alphas, sigmas):
        alpha_str = "(" + ", ".join(f"{a:.3g}" for a in alpha) + ")"
        sigma_str = "(" + ", ".join(f"{s:.3g}" for s in sigma) + ")"

        print(
            f"{K:4d} | "
            f"{alpha_str:<20} | "
            f"{sigma_str:<20} | "
            f"{res['ksd2']:12.4e} | "
            f"{res['pval']:8.3f} | "
            f"{res_exact['ksd2']:12.4e} | "
            f"{res_exact['pval']:8.3f}"
        )

if __name__ == '__main__':
    seed = 41
    rng_cpu, rng_gpu = make_rngs(seed)
    # Start with 2 dimensional case, non-stationary dynamics
    K = 2
    n_sim = 10000
    start_x = np.array([0.5, 0.5])
    sample_time = .05
    sigma = np.array([10., 0.])
    theta = np.array([2., 5.])
    n_Gillespie = int(1e4)
    Gillespie_popsize = int(1e5)
    
    # Generate data using gamma duality approach
    Gamma_data = sample_nonneutral_diffusion(theta, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    
    # Define quantities for EWF
    startT = 0.
    endT = sample_time
    Absorption = False
    changepoints = np.array([0.])
    alpha = np.array([[2., 5.]])
    sigma_EWF = np.array([10.])
    nonneutral = True
    selectionSetup = 0
    dominance_parameter = 0.
    selectionPolynomialDegree = 0
    selectionCoefficients = np.array([])

    filename = "EWF_outDiff.txt"

    # Initialise EWF class and call sampling function
    WF = EWF.WrightFisher(changepoints, alpha, nonneutral, sigma_EWF, selectionSetup, dominance_parameter, selectionPolynomialDegree, selectionCoefficients)
    # Run with first sampling time
    WF.DiffusionRunner(n_sim, start_x[0], startT, endT, Absorption, filename)

    EWF_data = np.loadtxt(filename)

    # Compare EWF vs gamma duality sampler
    plot_compare(EWF_data, Gamma_data[:, 0], sigma, endT, "EWF_v_Gamma_t_" + str(endT) + ".pdf")

    # Run with second sampling time
    sample_time = .25
    Gamma_data = sample_nonneutral_diffusion(theta, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    endT = sample_time
    WF.DiffusionRunner(n_sim, start_x[0], startT, endT, Absorption, filename)

    EWF_data = np.loadtxt(filename)

    # Compare EWF vs gamma duality sampler
    plot_compare(EWF_data, Gamma_data[:, 0], sigma, endT, "EWF_v_Gamma_t_" + str(endT) + ".pdf")

    # Run with third sampling time
    sample_time = .5
    Gamma_data = sample_nonneutral_diffusion(theta, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    endT = sample_time
    WF.DiffusionRunner(n_sim, start_x[0], startT, endT, Absorption, filename)

    EWF_data = np.loadtxt(filename)

    # Compare EWF vs gamma duality sampler
    plot_compare(EWF_data, Gamma_data[:, 0], sigma, endT, "EWF_v_Gamma_t_" + str(endT) + ".pdf")

    # Now check small-time dynamics
    sample_time = .01
    Gamma_data = sample_nonneutral_diffusion(theta, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    endT = sample_time
    WF.DiffusionRunner(n_sim, start_x[0], startT, endT, Absorption, filename)

    EWF_data = np.loadtxt(filename)

    # Compare EWF vs gamma duality sampler
    plot_compare(EWF_data, Gamma_data[:, 0], sigma, endT, "EWF_v_Gamma_t_" + str(endT) + ".pdf")

    # Next compare stationary dynamics
    sample_time = 50.

    # Generate samples from stationary distribution using gamma duality approach
    Gamma_data = sample_nonneutral_diffusion(theta, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    exact_data = sample_stationary(theta, sigma, n_sim, rng_cpu)
    x_vals = np.linspace(min(Gamma_data[:, 0]), max(Gamma_data[:, 1]), 1001)
    # Compute theoretical density
    plot_compare_stationary(Gamma_data, exact_data, alpha, sigma, "diffusion_stationary_2d.pdf")

    # Consider higher dimensions, here we can only compare stationary
    K = 3
    n_sim = 10000
    start_x = np.array([0.5, 0.2, 0.3])
    sample_time = 50.
    sigma = np.array([10., 0., 2.])
    alpha = np.array([2., 5., 3.])
    n_Gillespie = int(1e4)
    Gillespie_popsize = int(1e5)
    # For dimension 3 we can get nice plots
    Gamma_data = sample_nonneutral_diffusion(alpha, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    exact_data = sample_stationary(alpha, sigma, n_sim, rng_cpu)
    plot_tilted_vs_kde(alpha, sigma, rng_cpu, samples=Gamma_data, exact_samples=exact_data,
                                  n_per_side=250, levels=10, bw_adjust=1.5,
                                  cmap="Reds", line_color="k",
                                  title_left="Tilted-Dirichlet theoretical contours",
                                  title_middle="KDE from samples",
                                  title_right="Theoretical contours and samples",
                                  fname="Kdim_stationary.pdf", show_samples_on_middle=True, ksd_type="quad")

    # For higher dimensions we just check p-values for the KSD test
    Ks = np.array([4, 5, 10, 20], dtype=int)
    start_xs = [[0.1, 0.2, 0.3, 0.3], [0.5, 0.2, 0.1, 0.1, 0.1], 0.1 * np.ones(10), 0.05*np.ones(20)]
    sigmas = [[4., 3., 6., 0.], [10., 0., 2., 5., 7.], np.insert(rng_cpu.uniform(0.01, 50., 9), rng_cpu.integers(0, 10), 0.0), np.insert(rng_cpu.uniform(0.01, 50., 19), rng_cpu.integers(0, 20), 0.0)]
    alphas = [[1.5, 2., 1.8, 4.], [2., 5., 3., 6.5, 1.7], rng_cpu.uniform(1.3, 10., 10), rng_cpu.uniform(1.3, 10., 20)]
    samples, exact_samples = generate_higher_samples(Ks, alphas, sigmas, n_sim, start_xs, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
    KSD_stats, KSD_stats_exact = test_higher_dimensions(samples, exact_samples, Ks, alphas, sigmas, rng_cpu, "quad")
    print("KSD-test output in higher dimensions")
    print_higher_dim_results(KSD_stats, KSD_stats_exact, Ks, alphas, sigmas)