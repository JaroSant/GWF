from lauricella import *
from scipy.special import hyp1f1
import matplotlib.pyplot as plt
import time
from numpy.random import default_rng, SeedSequence

# Setting the seed for reproducibility
def make_rngs(seed: int):
    np.random.seed(seed)
    ss = SeedSequence(seed)
    rng = default_rng(ss.spawn(1)[0])
    return rng

def dirichlet_mgf_mc(alpha, s, rng, n=10_000):
    X = rng.dirichlet(alpha, size=n)    # shape (n,K)
    return float(np.mean(np.exp(X @ np.asarray(s, float))))

def fmt_vec(v, prec=3):
    v = np.asarray(v).ravel()
    return ", ".join(f"{x:.{prec}g}" for x in v)

def run_mgf_checks(alphas, sigmas, fname, rng):
    mgf_vals = np.zeros((10000, len(alphas)))
    j = 0
    for (a, s) in zip(alphas, sigmas):
        a = np.array(a)
        s = np.array(s)
        for i in range(10000):
            # Generate dirichlet rvs and compute mgf
            mgf_vals[i, j] = dirichlet_mgf_mc(a, s, rng)
        j += 1
    fig, ax = plt.subplots(2, 2, figsize=(6, 6))
    ax = ax.flatten() 
    for j in range(len(alphas)):
        val = lauricella_confluent(np.array(alphas[j]), np.array(sigmas[j]))
        ax[j].hist(mgf_vals[:, j], bins=100, density=True)
        ymin, ymax = ax[j].get_ylim()
        # superimpose Phi_2 function evaluation
        ax[j].vlines(
            val[0], ymin, ymax,
            color="tab:red"
        )
        ax[j].tick_params(axis='x', labelsize=12)
        ax[j].tick_params(axis='y', labelsize=12)
    fig.supylabel("Density", fontsize=16)
    fig.supxlabel("MGF values", fontsize=16)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

def test_lauricella_confluent(a_max, s_max, inc, fname, measure_runtime = False):
    err = []
    a_vals = np.linspace(0.001, a_max, inc)
    s_vals = np.linspace(0., s_max, inc)
    if measure_runtime:
        st = time.perf_counter()
    for a in a_vals:
        for b in a_vals:
            for s in s_vals:
                # evaluate Phi_2 function
                my_implementation = lauricella_confluent(np.array([a, b]), np.array([s, 0.]))
                # compute corresponding scipy function
                exact = hyp1f1(a, a+b, s)
                # compute relative error and store
                err.append([a, b, s, (my_implementation[0] - exact) / exact])
    if measure_runtime:
        en = time.perf_counter()
        print("average time per call = " + str((en - st) / (inc ** 3)))
    
    err = np.array(err)
    fig, ax = plt.subplots(1,3, figsize=(9,3), constrained_layout=True)
    ax[0].scatter(err[:, 0], err[:, -1], alpha=0.05, marker='+')
    ax[0].set_ylabel("Relative error", fontsize=16)
    ax[0].set_xlabel(r"$\alpha_1$", fontsize=16)
    ax[0].tick_params(axis='x', labelsize=12)
    ax[0].tick_params(axis='y', labelsize=12)
    ax[0].yaxis.offsetText.set_fontsize(12)
    ax[1].scatter(err[:, 1], err[:, -1], alpha=0.05, marker='+')
    ax[1].set_xlabel(r"$\alpha_2$", fontsize=16)
    ax[1].tick_params(axis='x', labelsize=12)
    ax[1].tick_params(axis='y', labelsize=12)
    ax[1].yaxis.offsetText.set_fontsize(12)
    ax[2].scatter(err[:, 2], err[:, -1], alpha=0.05, marker='+')
    ax[2].set_xlabel(r"$\sigma$", fontsize=16)
    ax[2].tick_params(axis='x', labelsize=12)
    ax[2].tick_params(axis='y', labelsize=12)
    ax[2].yaxis.offsetText.set_fontsize(12)
    plt.savefig(fname)
    plt.close()

if __name__ == '__main__':
    seed = 42
    rng = make_rngs(seed)
    # First test lauricella function in dimension K=2, comparing to scipy.special.hyp1f1
    a_max = 100.
    s_max = 500.
    inc = int(21)
    fname = "lauricella_hyp1f1_comparison.pdf"
    test_lauricella_confluent(a_max, s_max, inc, fname, True)
    
    # Now run MGF checks for the multidimensional case 
    alphas = [[1., 2., 3., 4., 5.], [0.1, 0.7, 0.3, 0.2], [1.4, 0.2, 3.9, 2.2, 1., 0.75], [1., 1., 1., 1., 1., 1., 1.]]
    sigmas = [[5., 4., 3., 2., 1.], [1.3, 0.3, 2.3, 3.3], [0.5, 1.2, 3.4, 9.3, 4.4, 0.], [1., 0.5, 1., 0.5, 1., 0.5, 2.]]
    fname = "lauricella_MGF.pdf"
    run_mgf_checks(alphas, sigmas, fname, rng)