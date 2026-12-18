"""
Benchmark harness: runtime + memory (RSS and tracemalloc peak) for multiple functions.

Requirements:
    pip install psutil pandas
"""

import time
import threading
import tracemalloc
import psutil
import gc
import random
import numpy as np
import pandas as pd
from typing import Callable, Dict, Any, Sequence
import matplotlib.pyplot as plt
import re
from numpy.random import default_rng, SeedSequence
import cupy as cp
import inspect

def _filter_kwargs(func, kwargs):
    """Return only keyword arguments accepted by func."""
    sig = inspect.signature(func)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}

# ---------------------------------------------------------------------------
# Helper: background sampler to poll process RSS peak
# ---------------------------------------------------------------------------
class _RssSampler:
    """Background thread that polls process RSS and records the peak (bytes)."""
    def __init__(self, poll_interval: float = 0.01):
        self._poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread = None
        self._peak = 0
        self._proc = psutil.Process()
    def _loop(self):
        while not self._stop_event.is_set():
            try:
                rss = self._proc.memory_info().rss
            except Exception:
                rss = 0
            if rss > self._peak:
                self._peak = rss
            self._stop_event.wait(self._poll_interval)
    def start(self):
        self._peak = 0
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
    @property
    def peak(self) -> int:
        return int(self._peak)

# ---------------------------------------------------------------------------
# The benchmark function
# ---------------------------------------------------------------------------
def benchmark_functions(funcs: Dict[str, Callable],
                        param_setups: Sequence[Dict[str, Any]],
                        n_reps: int = 10,
                        warmup: int = 1,
                        rng_seed: int = 12345,
                        poll_interval: float = 0.01,
                        verbose: bool = True) -> pd.DataFrame:
    """
    Run timing+memory measurements for a set of functions and parameter setups.

    Parameters
    ----------
    funcs : dict(name -> callable)
        Callables that accept keyword arguments (or a single dict argument).
    param_setups : sequence of dict
        Each dict contains kwargs to pass into the functions for one scenario.
    n_reps : int
        Number of measured repetitions per (func,params).
    warmup : int
        Number of warmup runs (not measured) to JIT/cache and stabilize allocations.
    rng_seed : int
        Base RNG seed used to reseed numpy and python.random before each run.
    poll_interval : float
        How often (s) to poll RSS for peak detection.
    verbose : bool
        Print progress.

    Returns
    -------
    pandas.DataFrame with columns:
       ['func', 'scenario_id', 'rep', 'elapsed_s', 'tracemalloc_peak_bytes', 'rss_peak_bytes']
    """
    results = []
    rss_sampler = _RssSampler(poll_interval=poll_interval)

    scenario_id = 0
    total_runs = len(funcs) * len(param_setups) * n_reps
    run_counter = 0

    for params in param_setups:
        scenario_id += 1
        for fname, f in funcs.items():
            # Warmups
            for w in range(warmup):
                # Small deterministic seeding for reproducibility across warmups:
                seed_warm = rng_seed + 1000 * scenario_id + w
                np.random.seed(seed_warm)
                random.seed(seed_warm)

                ss = SeedSequence(seed_warm)
                rng_cpu = default_rng(ss.spawn(1)[0])
                rng_gpu = cp.random.default_rng(ss.spawn(1)[0])

                params_warm = dict(params)
                params_warm["rng_cpu"] = rng_cpu
                params_warm["rng_gpu"] = rng_gpu

                gc.collect()
                # Accept either **params or single dict param
                filtered = _filter_kwargs(f, params_warm)
                f(**filtered)

            # Measured repetitions
            for rep in range(1, n_reps + 1):
                run_counter += 1
                if verbose:
                    print(f"[{run_counter}/{total_runs}] func={fname} scenario={scenario_id} rep={rep}")

                # deterministic reseed for this run
                seed_run = rng_seed + 1000 * scenario_id + rep

                np.random.seed(seed_run)
                random.seed(seed_run)

                # create fresh Generators for this run
                ss = SeedSequence(seed_run)
                rng_cpu = default_rng(ss.spawn(1)[0])
                rng_gpu = cp.random.default_rng(ss.spawn(1)[0])

                # inject into params if needed
                params_run = dict(params)
                params_run["rng_cpu"] = rng_cpu
                params_run["rng_gpu"] = rng_gpu

                gc.collect()

                # start tracemalloc and RSS sampler
                tracemalloc.start()
                rss_sampler.start()

                t0 = time.perf_counter()
                try:
                    # call function (accept either **params or single dict param)
                    filtered = _filter_kwargs(f, params_run)
                    f(**filtered)
                    ok = True
                except Exception as e:
                    # record failure as NaN values but keep exception info
                    ok = False
                    exc = e
                t1 = time.perf_counter()

                # stop samplers
                rss_sampler.stop()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                elapsed = float(t1 - t0)
                tracemalloc_peak = int(peak)
                rss_peak = int(rss_sampler.peak)

                results.append({
                    "func": fname,
                    "scenario_id": scenario_id,
                    "params_run": params_run,
                    "rep": rep,
                    "elapsed_s": elapsed if ok else np.nan,
                    "tracemalloc_peak_bytes": tracemalloc_peak if ok else np.nan,
                    "rss_peak_bytes": rss_peak if ok else np.nan,
                    "ok": ok,
                    "exception": None if ok else repr(exc)
                })

    df = pd.DataFrame(results)
    return df

# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import EWF_pybind as EWF
    from GWF import *
    
    # --- Example toy functions to compare ---
    def EWF_sampler(sample_time, start_x, alpha, sigma, n_sim):
        # a toy "slow" sampling: many allocations
        startT = 0.
        endT = sample_time
        Absorption = False
        changepoints = np.array([0.])
        nonneutral = True
        selectionSetup = 0
        dominance_parameter = 0.
        selectionPolynomialDegree = 0
        selectionCoefficients = np.array([])

        filename = "EWF_outMem.txt"

        WF = EWF.WrightFisher(changepoints, np.array([alpha]), nonneutral, np.array([sigma[0]]), selectionSetup, dominance_parameter, selectionPolynomialDegree, selectionCoefficients)
        WF.DiffusionRunner(n_sim, start_x[0], startT, endT, Absorption, filename)
        
        out = np.loadtxt(filename)
        
        return np.array(out)

    def Gamma_sampler(sample_time, start_x, alpha, sigma, rng_cpu, rng_gpu, n_sim):
        n_Gillespie = int(1e4)
        Gillespie_popsize = int(1e5)
        
        Gamma_data = sample_nonneutral_diffusion(alpha, sigma, n_sim, start_x, sample_time, n_Gillespie, Gillespie_popsize, rng_gpu, rng_cpu)
        
        return Gamma_data

    run_tests = True
    if run_tests:

        funcs = {
            "EWF": EWF_sampler,
            "Dual": Gamma_sampler,
        }

        # Param scenarios to test
        sample_times = np.arange(0.15, 0.8, 0.05)   # 0.10, 0.15, ..., 0.75

        sigmas = [
            np.array([2., 0.]),
            np.array([5., 0.]),
            np.array([10., 0.]),
        ]

        base_params = {
            "start_x": np.array([0.5, 0.5]),
            "alpha":   np.array([2., 5.]),
            "n_sim":    10000,
        }

        param_setups = [
            {
                **base_params,
                "sample_time": t,
                "sigma": s,
            }
            for s in sigmas
            for t in sample_times
        ]

        # Run benchmark (be careful with sizes, memory & time)
        df = benchmark_functions(funcs, param_setups, n_reps=10, warmup=1, rng_seed=2025, poll_interval=0.02)
        print(df.groupby("func")[["elapsed_s", "tracemalloc_peak_bytes", "rss_peak_bytes"]].median())

        # Persist results
        df.to_csv("benchmark_results.csv", index=False)
        print("Saved benchmark_results.csv")

    else:
        # --- Load CSV ---
        csv_path = "benchmark_results_old.csv"  # change if needed
        df = pd.read_csv(csv_path)

    # --- Ensure we have a numeric `sample_time` x-axis ---
    if "sample_time" not in df.columns:
        def extract_sample_time(p):
            # If already a dict-like with the key
            if isinstance(p, dict) and "sample_time" in p:
                return p["sample_time"]
            # Extract from the string representation: e.g., "'sample_time': 0.05"
            if isinstance(p, str):
                m = re.search(r"[\"']sample_time[\"']\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", p)
                if m:
                    return float(m.group(1))
            return pd.NA

        df["sample_time"] = df["params"].apply(extract_sample_time) if "params" in df.columns else pd.NA

    def extract_sample_time(p):
        if isinstance(p, dict) and "sample_time" in p:
            return float(p["sample_time"])
        if isinstance(p, str):
            m = re.search(r"sample_time'\s*:\s*np\.float64\(([^)]+)\)", p)
            if m:
                return float(m.group(1))
        return np.nan

    def extract_sigma0(p):
        if isinstance(p, dict) and "sigma" in p:
            return float(p["sigma"][0])
        if isinstance(p, str):
            m = re.search(r"sigma'\s*:\s*array\(\[([0-9eE\.\+\-]+)", p)
            if m:
                return float(m.group(1))
        return np.nan

    df["sample_time"] = df["params_run"].apply(extract_sample_time)
    df["sigma0"] = df["params_run"].apply(extract_sigma0)

    df = df[df["ok"]].copy()
    df = df[df["sample_time"] > 0.1].copy()
    df["tracemalloc_peak_mb"] = df["tracemalloc_peak_bytes"] / (1024**2)

    agg = (
        df.groupby(["func", "sigma0", "sample_time"], as_index=False)
        .agg(elapsed_s=("elapsed_s", "mean"))
        .sort_values(["sigma0", "sample_time", "func"])
    )
    sigmas_to_plot = [2.0, 5.0, 10.0]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True,
        constrained_layout=True
    )

    for ax, sigma0 in zip(axes, sigmas_to_plot):
        sub = agg[agg["sigma0"] == sigma0]

        for func, g in sub.groupby("func"):
            ax.plot(
                g["sample_time"],
                g["elapsed_s"],
                marker="o",
                label=func
            )

        ax.set_title(rf"$\sigma_0 = {sigma0}$", fontsize=16)
        if ax == axes[0]:
            ax.set_xlabel("(a)", fontsize=14)
        elif ax == axes[1]:
            ax.set_xlabel("(b)", fontsize=14)
        elif ax == axes[2]:
            ax.set_xlabel("(c)", fontsize=14)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Runtime (s, log scale)", fontsize=14)
    axes[1].legend(title="Sampler", fontsize=12)
    fig.supxlabel("Time increment", fontsize=14)

    plt.savefig("runtime_benchmarks_by_sigma.pdf", dpi=200)