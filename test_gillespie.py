# ============================================================
# Minimal Gillespie diagnostics script
# ============================================================

import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
from numpy.random import default_rng
from scipy.stats import norm
from GWF import *

# ---------------- RNG setup ----------------
seed = 42
rng = default_rng(seed)
cp.random.seed(seed)
cupy_rng = cp.random.default_rng(seed)

# ---------------- Gillespie wrapper ----------------
def run_gillespie_modulus(
    start_x,
    sample_time,
    sigma,
    theta,
    n_reps,
    popsize,
    cupy_rng
):
    """
    Runs Gillespie KD and returns modulus (sum of coordinates) samples.
    """
    init_pop = cp.array(start_x * popsize, dtype=cp.int32)
    out = Gillespie_kernel_gpu_parallel(
        n_reps,
        init_pop,
        sigma,
        theta,
        sample_time,
        cupy_rng
    ).get()
    return np.sum(out, axis=1)


def empirical_pmf(samples):
    vals, counts = np.unique(samples, return_counts=True)
    probs = counts.astype(float) / counts.sum()
    return vals, probs

# ============================================================
# (i) PMF comparison across times and population sizes
# ============================================================

def plot_time_panels(
    start_x,
    sigma,
    theta,
    times=(0.01, 0.1, 0.2),
    popsizes=(10_000, 100_000, 1_000_000),
    n_reps=100_000
):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, t in zip(axes, times):
        for G in popsizes:
            samples = run_gillespie_modulus(
                start_x, t, sigma, theta, n_reps, G, cupy_rng
            )
            x, p = empirical_pmf(samples)
            label = rf"$|\mathbf{{N}}_t|={G:,}$"
            ax.plot(x, p, label=label)

        ax.set_title(f"t = {t}")
        ax.set_xlabel(r"$N_t$")
        ax.legend()

    axes[0].set_ylabel("probability")
    plt.tight_layout()
    plt.savefig("InitialPopSize_new.pdf")
    plt.close()


# ============================================================
# (ii) Gaussian approximation vs PMF for varying sigma
# ============================================================

def plot_sigma_panels(
    start_x,
    sigmas=(5., 10., 25., 50.),
    theta=None,
    sample_time=0.001,
    popsize=10_000_000,
    n_reps=100_000
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, splus in zip(axes, sigmas):
        sigma = np.array([splus, 0.])
        samples = run_gillespie_modulus(
            start_x, sample_time, sigma, theta, n_reps, popsize, cupy_rng
        )

        x, p = empirical_pmf(samples)
        ax.plot(x, p, "+", label="Empirical")

        rpl = 0.5 * ((np.dot(sigma, start_x) - np.sum(theta) + 1.) + np.sqrt(((np.dot(sigma, start_x) - np.sum(theta) + 1.)**2) + 4.*(np.dot(theta, sigma))))
        rmi = 0.5 * ((np.dot(sigma, start_x) - np.sum(theta) + 1.) - np.sqrt(((np.dot(sigma, start_x) - np.sum(theta) + 1.)**2) + 4.*(np.dot(theta, sigma))))
        vt = (rpl - rmi * np.exp(-0.5 * sample_time * (rpl - rmi))) / (1. - np.exp(-0.5 * sample_time * (rpl - rmi)))
        v = vt / 3.
        
        xs = np.linspace(x.min(), x.max(), 800)
        ax.plot(xs, norm.pdf(xs, loc=vt, scale=np.sqrt(v)), label="Gaussian")

        ax.set_title(fr"$\boldsymbol{{\sigma}}$ = ({splus:.2g}, 0)")
        ax.set_xlabel(r"$N_t$")
        ax.legend()

    plt.tight_layout()
    plt.savefig("GaussianFit.pdf")
    plt.close()


# ============================================================
# Run everything
# ============================================================

if __name__ == "__main__":

    # model parameters
    start_x = np.array([0.5, 0.5], dtype=float)
    theta   = np.array([2., 5.], dtype=float)
    sigma   = np.array([10., 0.], dtype=float)

    # (i) time comparison
    plot_time_panels(
        start_x=start_x,
        sigma=sigma,
        theta=theta,
        times=(0.01, 0.05, 0.1),
        popsizes=(10_000, 100_000, 1_000_000),
        n_reps=100_000
    )

    # (ii) sigma comparison with Gaussian overlay
    plot_sigma_panels(
        start_x=start_x,
        sigmas=(5., 10., 25., 50.),
        theta=theta,
        sample_time=0.001,
        popsize=10_000_000,
        n_reps=100_000
    )
