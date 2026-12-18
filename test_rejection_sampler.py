import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.random import default_rng, SeedSequence
from GWF import *
from rejection_sampler import *
from poisson_rejection_sampler import *

def make_rngs(seed: int):
    np.random.seed(seed)
    cp.random.seed(seed)

    ss = SeedSequence(seed)

    rng_cpu = default_rng(ss.spawn(1)[0])
    rng_gpu = cp.random.default_rng(ss.spawn(1)[0])

    return rng_cpu, rng_gpu

# ------------------------------------------------------------
# Timing helper
# ------------------------------------------------------------
def time_call(func, n_reps=3):
    times = []
    for _ in range(n_reps):
        gc.collect()
        t0 = time.perf_counter()
        func()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.mean(times)

# ------------------------------------------------------------
# Benchmark configuration
# ------------------------------------------------------------
seed = 42
cpu_rng, cupy_rng = make_rngs(seed)

Ks = [2, 5, 10]

alphas = [
    cpu_rng.uniform(0.01, 10., 2),#np.array([2., 5.]),
    cpu_rng.uniform(0.01, 10., 5),#np.array([2., 5., 3., 4., 1.5]),
    cpu_rng.uniform(0.01, 10., 10)#np.array([2., 5., 3., 4., 1.5, 6., 7., 2., 3., 2.])
]

sigmas_base = [
    np.array([5., 0.]),
    np.array([5., 0., 5., 3., 1.]),
    np.array([5., 0., 5., 3., 1., 5., 2., 2., 3., 4.])
]

sigma_Km1 = [0., 5., 5.]

sigma_levels = [[10., 30., 50.], [10., 15., 20.], [10., 13.5, 17.]]#[[10., 100., 200.], [10., 15., 20.], [10., 13.5, 17.]]

n_sim = 10_000
max_m = 50
n_reps = 10
seed = 42

results = []
run_tests = True

# ------------------------------------------------------------
# Main benchmark loop 
# ------------------------------------------------------------
if run_tests:
    for i, K in enumerate(Ks):
        alpha = alphas[i]
        sigma_base = sigmas_base[i]

        for s0 in sigma_levels[i]:
            sigma = sigma_base.copy()
            sigma[0] = s0

            print(f"\nK={K}, sigma={sigma}")

            # ----------------------------
            # Exact stationary sampler
            # ----------------------------
            def exact_sampler():
                sample_stationary(
                    alpha=alpha,
                    sigma=sigma,
                    n_sim=n_sim,
                    rng=cpu_rng,
                    max_m=max_m
                )

            t_exact = time_call(exact_sampler, n_reps=n_reps)

            results.append({
                "sampler": "Dual scheme",
                "K": K,
                "sigma0": s0 - sigma_Km1[i],
                "runtime_s": t_exact
            })

            print(f"  Stationary sampler: {t_exact:.3e} s")

            # ----------------------------
            # GPU rejection sampler
            # ----------------------------
            def rejection_sampler():
                sample_exp_tilted_dirichlet_gpu(
                    alpha=alpha,
                    sigma=sigma,
                    n_samples=n_sim,
                    rng=cupy_rng
                )

            t_reject = time_call(rejection_sampler, n_reps=n_reps)

            results.append({
                "sampler": "Neutral scheme",
                "K": K,
                "sigma0": s0 - sigma_Km1[i],
                "runtime_s": t_reject
            })

            print(f"  GPU rejection: {t_reject:.3e} s")


            if K == 2:
                # ----------------------------
                # GPU Poisson rejection sampler
                # ----------------------------
                def poisson_rejection_sampler():
                    sample_exp_tilted_dirichlet_poisson_gpu(
                        alpha=alpha, 
                        sigma=sigma, 
                        n_samples=n_sim, 
                        rng=cupy_rng
                    )

                t_pois = time_call(poisson_rejection_sampler, n_reps=n_reps)

                results.append({
                    "sampler": "Poisson scheme",
                    "K": K,
                    "sigma0": s0 - sigma_Km1[i],
                    "runtime_s": t_pois
                })

                print(f"  GPU Poisson rejection: {t_pois:.3e} s")

    # ------------------------------------------------------------
    # Results dataframe
    # ------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv("stationary_sampler_benchmark.csv", index=False)
    print("\nSaved stationary_sampler_benchmark.csv")
else:
    df = pd.read_csv("stationary_sampler_benchmark.csv")
# ------------------------------------------------------------
# Plot runtime vs sigma (one panel per K)
# ------------------------------------------------------------
fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
    sharey=True,
    constrained_layout=True
)

handles = {}
for ax, K in zip(axes, Ks):
    sub = df[df["K"] == K]

    for sampler, g in sub.groupby("sampler"):
        if sampler == "Dual scheme":
            col = "C1"
        elif sampler == "Neutral scheme":
            col = "C0"
        elif sampler == "Poisson scheme":
            col = "C2"
        else:
            col = "C3"
        line, = ax.plot(
            g["sigma0"],
            g["runtime_s"],
            marker="o",
            label=sampler,
            color=col
        )
        handles.setdefault(sampler, line)

    ax.set_title(f"K = {K}", fontsize=16)
    if ax == axes[0]:
        ax.set_xlabel("(a)", fontsize=14)
    elif ax == axes[1]:
        ax.set_xlabel("(b)", fontsize=14)
    elif ax == axes[2]:
        ax.set_xlabel("(c)", fontsize=14)
    fig.supxlabel(r"$\sigma_{(K)} - \sigma_{(K-1)}$", fontsize=14)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Runtime (seconds, log scale)", fontsize=14)
#axes[1].legend()
fig.legend(handles.values(), handles.keys(), loc=(0.375,0.8))
plt.savefig("stationary_sampler_runtime_vs_sigma.pdf", dpi=200)
plt.close()
