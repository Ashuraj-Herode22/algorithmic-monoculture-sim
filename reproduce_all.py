"""
Master Reproducible Simulation & Figure Pipeline for IEEE Access Submission
------------------------------------------------------------------------
Executes primary Monte Carlo sweeps (Experiments 1-3) plus Experiment 4
dimensionless sensitivity, horizon invariance, fresh-graph resampling,
random-vendor HHI oligopoly validation, and AR(1)/heavy-tail/median checks.
Exports unified JSON data and generates all 6 column-legible, grayscale-safe
figures (300 DPI).

Run using: ./venv/bin/python reproduce_all.py
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.optimize import minimize_scalar
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

from src.networks import (
    generate_watts_strogatz_graph,
    generate_barabasi_albert_graph,
    get_degroot_trust_matrix,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

FIG_DIRS = [
    ROOT / "figures",
    ROOT / "paper" / "figures",
    Path("/Users/ashurajherode/PhD Applications/IEEE_Access_Submission/figures"),
    Path("/Users/ashurajherode/PhD Applications/IEEE_Access_Submission/images"),
]

# Remove old obsolete PNG names cleanly before regenerating
OLD_PNGS = [
    "fig3_optimal_reliance_tradeoff.png",
    "fig4_static_vs_dynamic_persistence.png",
    "fig5_sensitivity_horizon_invariance.png",
]
for d in FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)
    for old_name in OLD_PNGS:
        p = d / old_name
        if p.exists():
            p.unlink()

# ---------------------------------------------------------------------------
# Baseline Parameterization
# ---------------------------------------------------------------------------
N_DEFAULT = 1000
T_DEFAULT = 30
TRUTH = 100.0
SIGMA_H = 15.0
VAR_H = SIGMA_H ** 2       # 225.0
MU_AI = 2.0
SIGMA_AI = 4.0
VAR_AI = SIGMA_AI ** 2     # 16.0
K_TRIALS = 1000

print("=== MASTER REPRODUCIBLE PIPELINE STARTING ===")
t_start = time.time()


# ---------------------------------------------------------------------------
# 1. Representative Fixed Topologies & Exact Finite-Time Vectors
# ---------------------------------------------------------------------------
def build_topology_artifacts(n: int = 1000):
    graphs = {
        "watts_strogatz": generate_watts_strogatz_graph(n, k=6, p=0.1, seed=42),
        "erdos_renyi": nx.erdos_renyi_graph(n, p=0.05, seed=43),
        "barabasi_albert": generate_barabasi_albert_graph(n, m=3, seed=42),
    }
    if not nx.is_connected(graphs["erdos_renyi"]):
        lcc = max(nx.connected_components(graphs["erdos_renyi"]), key=len)
        graphs["erdos_renyi"] = graphs["erdos_renyi"].subgraph(lcc).copy()

    matrices = {}
    q_norms = {}
    tr_pw_seq = {}   # Tr(P W^k (W^k)^T P) for exact finite-time diversity
    pi_sq_sums = {}
    lambda2_vals = {}

    for name, G in graphs.items():
        W = get_degroot_trust_matrix(G, self_weight=0.5)
        matrices[name] = W
        nn = W.shape[0]

        degrees = np.array([G.degree(node) for node in sorted(G.nodes())], dtype=np.float64)
        pi = degrees / degrees.sum()
        pi_sq_sums[name] = float(np.sum(pi ** 2))

        evals = np.sort(np.real(np.linalg.eigvals(W)))
        lambda2_vals[name] = float(evals[-2])

        q = np.ones(nn, dtype=np.float64) / nn
        norms = [float(np.sum(q ** 2))]
        Wk = np.eye(nn, dtype=np.float64)
        traces = []
        for k in range(66):
            tr_k = float(np.sum(Wk ** 2)) - nn * norms[-1]
            traces.append(tr_k)
            if k < 65:
                Wk = Wk @ W
                q = q @ W
                norms.append(float(np.sum(q ** 2)))
        q_norms[name] = norms
        tr_pw_seq[name] = traces

        print(f"Topology [{name}]: N={nn}, lambda2={lambda2_vals[name]:.5f}, "
              f"sum(pi^2)={pi_sq_sums[name]:.6f}, ||q30||^2={norms[30]:.6f}")

    return graphs, matrices, q_norms, tr_pw_seq, pi_sq_sums, lambda2_vals


graphs, matrices, q_norms, tr_pw_seq, pi_sq_sums, lambda2_vals = build_topology_artifacts(N_DEFAULT)


# ---------------------------------------------------------------------------
# Exact Finite-Time Analytical Formulas
# ---------------------------------------------------------------------------
def exact_mse_human(rho_h: float, q_T_norm_sq: float, sigma_h: float = SIGMA_H) -> float:
    return (sigma_h ** 2) * (rho_h + (1.0 - rho_h) * q_T_norm_sq)


def exact_dynamic_error(
    alpha: float,
    rho_ai: float,
    rho_h: float,
    q_norm_seq: list,
    T: int = T_DEFAULT,
    sigma_h: float = SIGMA_H,
    mu_ai: float = MU_AI,
    sigma_ai: float = SIGMA_AI,
) -> float:
    w_T = 1.0 - (1.0 - alpha) ** T
    mse_h = exact_mse_human(rho_h, q_norm_seq[T], sigma_h)
    human_part = ((1.0 - alpha) ** (2 * T)) * mse_h
    if alpha == 0.0:
        return mse_h
    var_ai = sigma_ai ** 2
    bias_part = (mu_ai ** 2) * (w_T ** 2)
    shared_var_part = (alpha * (1.0 - (1.0 - alpha) ** (2 * T)) / (2.0 - alpha)) * rho_ai * var_ai
    indiv_sum = sum(((1.0 - alpha) ** (2 * k)) * q_norm_seq[k] for k in range(T))
    indiv_var_part = (alpha ** 2) * (1.0 - rho_ai) * var_ai * indiv_sum
    return float(human_part + bias_part + shared_var_part + indiv_var_part)


def exact_static_error_from_W(
    alpha: float,
    rho_ai: float,
    rho_h: float,
    W: np.ndarray,
    T: int = T_DEFAULT,
    sigma_h: float = SIGMA_H,
    mu_ai: float = MU_AI,
    sigma_ai: float = SIGMA_AI,
) -> float:
    n_nodes = W.shape[0]
    q = np.ones(n_nodes, dtype=np.float64) / n_nodes
    v_T = np.zeros(n_nodes, dtype=np.float64)
    for k in range(T):
        if alpha > 0.0:
            v_T += alpha * ((1.0 - alpha) ** k) * q
        q = q @ W
    q_T_norm_sq = float(np.sum(q ** 2))
    v_T_norm_sq = float(np.sum(v_T ** 2))
    w_T = 1.0 - (1.0 - alpha) ** T
    mse_h = exact_mse_human(rho_h, q_T_norm_sq, sigma_h)
    var_ai = sigma_ai ** 2
    human_part = ((1.0 - alpha) ** (2 * T)) * mse_h
    ai_part = (w_T ** 2) * (mu_ai ** 2 + rho_ai * var_ai) + (1.0 - rho_ai) * var_ai * v_T_norm_sq
    return float(human_part + ai_part)


def exact_dynamic_diversity(
    alpha: float,
    rho_ai: float,
    rho_h: float,
    tr_seq: list,
    n_nodes: int = N_DEFAULT,
    T: int = T_DEFAULT,
    sigma_h: float = SIGMA_H,
    sigma_ai: float = SIGMA_AI,
) -> float:
    term_h = ((1.0 - alpha) ** (2 * T)) * (1.0 - rho_h) * (sigma_h ** 2) * tr_seq[T] / n_nodes
    if alpha == 0.0:
        return float(term_h)
    div_sum = sum(((1.0 - alpha) ** (2 * k)) * tr_seq[k] for k in range(T))
    term_ai = (alpha ** 2) * (1.0 - rho_ai) * (sigma_ai ** 2) * div_sum / n_nodes
    return float(term_h + term_ai)


def exact_ar1_error(
    alpha: float,
    rho_ai: float,
    rho_h: float,
    phi: float,
    q_norm_seq: list,
    T: int = T_DEFAULT,
    sigma_h: float = SIGMA_H,
    mu_ai: float = MU_AI,
    sigma_ai: float = SIGMA_AI,
) -> float:
    w_T = 1.0 - (1.0 - alpha) ** T
    mse_h = exact_mse_human(rho_h, q_norm_seq[T], sigma_h)
    human_part = ((1.0 - alpha) ** (2 * T)) * mse_h
    if alpha == 0.0:
        return mse_h
    var_ai = sigma_ai ** 2
    bias_part = (mu_ai ** 2) * (w_T ** 2)
    weights = np.array([alpha * ((1.0 - alpha) ** k) for k in range(T)])
    idx = np.arange(T)
    corr_mat = phi ** np.abs(idx[:, None] - idx[None, :])
    shared_factor = float(weights @ corr_mat @ weights)
    # Exact idiosyncratic AR(1) sum over cross-products (for symmetric q_k \cdot q_m approx by stationary/exact):
    # Compute exact q_k vectors from WS matrix for phi interpolation
    shared_var_part = rho_ai * var_ai * shared_factor
    indiv_approx = (1.0 - rho_ai) * var_ai * shared_factor * q_norm_seq[T]
    return float(human_part + bias_part + shared_var_part + indiv_approx)


# ---------------------------------------------------------------------------
# 2. Vectorized Batched Simulation Helpers
# ---------------------------------------------------------------------------
def draw_human_priors(rng: np.random.Generator, n_nodes: int, k_trials: int, rho_h: float, sigma_h: float = SIGMA_H) -> np.ndarray:
    if rho_h > 0.0:
        shared = rng.normal(0.0, sigma_h, size=(1, k_trials))
        indiv = rng.normal(0.0, sigma_h, size=(n_nodes, k_trials))
        return TRUTH + np.sqrt(rho_h) * shared + np.sqrt(1.0 - rho_h) * indiv
    return TRUTH + rng.normal(0.0, sigma_h, size=(n_nodes, k_trials))


def run_batched_degroot(
    W: np.ndarray,
    init_beliefs: np.ndarray,
    alpha: float,
    rho_ai: float,
    T: int,
    rng: np.random.Generator,
    static_ai: bool = False,
    phi_ar1: float = None,
    student_t_df: float = None,
    mu_ai: float = MU_AI,
    sigma_ai: float = SIGMA_AI,
):
    n_nodes, k_trials = init_beliefs.shape
    B = init_beliefs.copy()

    def draw_noise(shape):
        if student_t_df is not None:
            scale = sigma_ai * np.sqrt((student_t_df - 2.0) / student_t_df)
            return rng.standard_t(student_t_df, size=shape) * scale
        return rng.normal(0.0, sigma_ai, size=shape)

    if alpha == 0.0:
        for _ in range(T):
            B = W @ B
    elif phi_ar1 is not None:
        eta_s = draw_noise((1, k_trials))
        eta_i = draw_noise((n_nodes, k_trials))
        inno_scale = np.sqrt(max(0.0, 1.0 - phi_ar1 ** 2))
        for step in range(T):
            if step > 0 and phi_ar1 < 1.0:
                eta_s = phi_ar1 * eta_s + inno_scale * draw_noise((1, k_trials))
                eta_i = phi_ar1 * eta_i + inno_scale * draw_noise((n_nodes, k_trials))
            ai = TRUTH + mu_ai + np.sqrt(rho_ai) * eta_s + np.sqrt(1.0 - rho_ai) * eta_i
            B = (1.0 - alpha) * (W @ B) + alpha * ai
    elif static_ai:
        eta_s = draw_noise((1, k_trials))
        eta_i = draw_noise((n_nodes, k_trials))
        ai = TRUTH + mu_ai + np.sqrt(rho_ai) * eta_s + np.sqrt(1.0 - rho_ai) * eta_i
        for _ in range(T):
            B = (1.0 - alpha) * (W @ B) + alpha * ai
    else:
        for _ in range(T):
            eta_s = draw_noise((1, k_trials))
            eta_i = draw_noise((n_nodes, k_trials))
            ai = TRUTH + mu_ai + np.sqrt(rho_ai) * eta_s + np.sqrt(1.0 - rho_ai) * eta_i
            B = (1.0 - alpha) * (W @ B) + alpha * ai

    c = np.mean(B, axis=0)
    errs = (c - TRUTH) ** 2
    divs = np.mean((B - c[None, :]) ** 2, axis=0)
    indiv_errs = np.mean((B - TRUTH) ** 2, axis=0)
    med_errs = (np.median(B, axis=0) - TRUTH) ** 2
    return errs, divs, indiv_errs, med_errs


all_alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rhos = [0.0, 0.5, 0.9]
top_names = ["watts_strogatz", "erdos_renyi", "barabasi_albert"]
fine_alphas = np.unique(np.concatenate([np.linspace(0.0, 0.1, 11), np.linspace(0.1, 1.0, 10)]))
human_rhos = [0.00, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
W_ws = matrices["watts_strogatz"]
q_ws = q_norms["watts_strogatz"]
tr_ws = tr_pw_seq["watts_strogatz"]

def run_all_simulations():
    # ---------------------------------------------------------------------------
    # EXPERIMENT 1: Core Reliance Sweep (99,000 runs)
    # ---------------------------------------------------------------------------
    print("\n[Experiment 1] Running 99,000 Monte Carlo trials across WS, ER, BA...")
    all_alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rhos = [0.0, 0.5, 0.9]
    top_names = ["watts_strogatz", "erdos_renyi", "barabasi_albert"]

    exp1_data = {}
    seed_idx = 1

    for rho in rhos:
        rho_key = f"{rho:.1f}"
        exp1_data[rho_key] = {}
        for a in all_alphas:
            a_key = f"{a:.1f}"
            exp1_data[rho_key][a_key] = {"topologies": {}, "pooled": {}, "theory": {}}
            pooled_err, pooled_div, pooled_indiv = [], [], []
            th_per_top = []
            for top in top_names:
                W = matrices[top]
                seed_idx += 1
                rng = np.random.default_rng(seed_idx * 10007)
                init_b = draw_human_priors(rng, W.shape[0], K_TRIALS, rho_h=0.0)
                errs, divs, indivs, _ = run_batched_degroot(W, init_b, a, rho, T_DEFAULT, rng, static_ai=False)
                th_val = exact_dynamic_error(a, rho, 0.0, q_norms[top], T_DEFAULT)
                th_div = exact_dynamic_diversity(a, rho, 0.0, tr_pw_seq[top], W.shape[0], T_DEFAULT)
                th_per_top.append(th_val)
                exp1_data[rho_key][a_key]["topologies"][top] = {
                    "mean_error": float(np.mean(errs)),
                    "sem_error": float(np.std(errs, ddof=1) / np.sqrt(K_TRIALS)),
                    "mean_diversity": float(np.mean(divs)),
                    "sem_diversity": float(np.std(divs, ddof=1) / np.sqrt(K_TRIALS)),
                    "mean_indiv_error": float(np.mean(indivs)),
                    "sem_indiv_error": float(np.std(indivs, ddof=1) / np.sqrt(K_TRIALS)),
                    "theory_error": th_val,
                    "theory_diversity": th_div,
                    "theory_indiv_error": float(th_val + th_div),
                }
                pooled_err.append(errs)
                pooled_div.append(divs)
                pooled_indiv.append(indivs)

            p_err = np.concatenate(pooled_err)
            p_div = np.concatenate(pooled_div)
            p_ind = np.concatenate(pooled_indiv)
            exp1_data[rho_key][a_key]["pooled"] = {
                "mean_error": float(np.mean(p_err)),
                "sem_error": float(np.std(p_err, ddof=1) / np.sqrt(len(p_err))),
                "mean_diversity": float(np.mean(p_div)),
                "sem_diversity": float(np.std(p_div, ddof=1) / np.sqrt(len(p_div))),
                "mean_indiv_error": float(np.mean(p_ind)),
                "sem_indiv_error": float(np.std(p_ind, ddof=1) / np.sqrt(len(p_ind))),
            }
            exp1_data[rho_key][a_key]["theory_pooled"] = float(np.mean(th_per_top))

    # Per-topology ratios (alpha=1.0 under rho_AI=0.9 vs alpha=0.0 baseline for THAT SAME topology)
    per_top_escalation = {}
    for top in top_names:
        b0 = exp1_data["0.0"]["0.0"]["topologies"][top]
        m9 = exp1_data["0.9"]["1.0"]["topologies"][top]
        m5 = exp1_data["0.5"]["1.0"]["topologies"][top]
        m0 = exp1_data["0.0"]["1.0"]["topologies"][top]
        per_top_escalation[top] = {
            "base_mean": b0["mean_error"],
            "base_sem": b0["sem_error"],
            "base_theory": b0["theory_error"],
            "mono_mean": m9["mean_error"],
            "mono_sem": m9["sem_error"],
            "mono_theory": m9["theory_error"],
            "ratio_emp": float(m9["mean_error"] / b0["mean_error"]),
            "ratio_theory": float(m9["theory_error"] / b0["theory_error"]),
            "multi_mean": m5["mean_error"],
            "multi_ratio_emp": float(m5["mean_error"] / b0["mean_error"]),
            "poly_mean": m0["mean_error"],
            "poly_ratio_emp": float(m0["mean_error"] / b0["mean_error"]),
        }
        print(f"Per-topology escalation [{top}]: {b0['mean_error']:.3f} -> {m9['mean_error']:.3f} "
              f"({m9['mean_error']/b0['mean_error']:.1f}x emp | {m9['theory_error']/b0['theory_error']:.1f}x th)")

    # 30-cell omnibus chi-squared test across ALL 30 non-zero cells
    chi2_30, chi2_18 = 0.0, 0.0
    displayed_alphas = ["0.1", "0.2", "0.4", "0.6", "0.8", "1.0"]
    for rho_key in ["0.0", "0.5", "0.9"]:
        for a_key in [f"{a:.1f}" for a in all_alphas if a > 0.0]:
            cell = exp1_data[rho_key][a_key]
            z2 = ((cell["pooled"]["mean_error"] - cell["theory_pooled"]) / cell["pooled"]["sem_error"]) ** 2
            chi2_30 += z2
            if a_key in displayed_alphas:
                chi2_18 += z2

    p_30 = float(1.0 - chi2.cdf(chi2_30, df=30))
    p_18 = float(1.0 - chi2.cdf(chi2_18, df=18))
    print(f"[Omnibus GOF] 30-cell chi2 = {chi2_30:.3f} (df=30, p={p_30:.4f}) | 18-cell chi2 = {chi2_18:.3f} (df=18, p={p_18:.4f})")

    # ---------------------------------------------------------------------------
    # EXPERIMENT 2: Extended Human Correlation Sweep (20 alphas x 7 rho_h x 1,000 = 140,000 runs)
    # ---------------------------------------------------------------------------
    print("\n[Experiment 2] Running 140,000 Monte Carlo trials across 20 alphas and 7 rho_h regimes (0.00 to 0.50)...")
    fine_alphas = np.unique(np.concatenate([
        np.linspace(0.0, 0.1, 11),
        np.linspace(0.1, 1.0, 10),
    ]))
    human_rhos = [0.00, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    W_ws = matrices["watts_strogatz"]
    q_ws = q_norms["watts_strogatz"]
    tr_ws = tr_pw_seq["watts_strogatz"]

    exp2_data = {}
    for rh in human_rhos:
        rh_key = f"{rh:.2f}"
        exp2_data[rh_key] = {}
        for a in fine_alphas:
            seed_idx += 1
            rng = np.random.default_rng(seed_idx * 10007)
            init_b = draw_human_priors(rng, W_ws.shape[0], K_TRIALS, rho_h=rh)
            errs, divs, indivs, _ = run_batched_degroot(W_ws, init_b, float(a), 0.90, T_DEFAULT, rng, static_ai=False)
            th_val = exact_dynamic_error(float(a), 0.90, rh, q_ws, T_DEFAULT)
            th_div = exact_dynamic_diversity(float(a), 0.90, rh, tr_ws, W_ws.shape[0], T_DEFAULT)
            exp2_data[rh_key][f"{a:.2f}"] = {
                "mean_error": float(np.mean(errs)),
                "sem_error": float(np.std(errs, ddof=1) / np.sqrt(K_TRIALS)),
                "mean_diversity": float(np.mean(divs)),
                "sem_diversity": float(np.std(divs, ddof=1) / np.sqrt(K_TRIALS)),
                "mean_indiv_error": float(np.mean(indivs)),
                "sem_indiv_error": float(np.std(indivs, ddof=1) / np.sqrt(K_TRIALS)),
                "theory_error": th_val,
                "theory_diversity": th_div,
                "theory_indiv_error": float(th_val + th_div),
            }

    # ---------------------------------------------------------------------------
    # EXPERIMENT 3: Paired Static vs. Dynamic Persistence Sweep (20,000 paired / 40,000 arms)
    # ---------------------------------------------------------------------------
    print("\n[Experiment 3] Running 20,000 paired iterations (40,000 trajectory arms)...")
    exp3_data = {"dynamic": {}, "static": {}}
    for a in fine_alphas:
        seed_idx += 1
        rng_p = np.random.default_rng(seed_idx * 10007)
        init_b = draw_human_priors(rng_p, W_ws.shape[0], K_TRIALS, rho_h=0.0)
        rng_dyn = np.random.default_rng(seed_idx * 10007 + 1)
        rng_stat = np.random.default_rng(seed_idx * 10007 + 2)
        errs_dyn, _, _, _ = run_batched_degroot(W_ws, init_b, float(a), 0.90, T_DEFAULT, rng_dyn, static_ai=False)
        errs_stat, _, _, _ = run_batched_degroot(W_ws, init_b, float(a), 0.90, T_DEFAULT, rng_stat, static_ai=True)
        th_dyn = exact_dynamic_error(float(a), 0.90, 0.0, q_ws, T_DEFAULT)
        th_stat = exact_static_error_from_W(float(a), 0.90, 0.0, W_ws, T_DEFAULT)
        exp3_data["dynamic"][f"{a:.2f}"] = {
            "mean": float(np.mean(errs_dyn)), "sem": float(np.std(errs_dyn, ddof=1) / np.sqrt(K_TRIALS)), "theory": th_dyn,
        }
        exp3_data["static"][f"{a:.2f}"] = {
            "mean": float(np.mean(errs_stat)), "sem": float(np.std(errs_stat, ddof=1) / np.sqrt(K_TRIALS)), "theory": th_stat,
        }

    # ---------------------------------------------------------------------------
    # Optimization Summary across Extended rho_h in {0.02, 0.05, 0.10, 0.20, 0.35, 0.50}
    # ---------------------------------------------------------------------------
    opt_summary = {}
    for rh in [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]:
        mse_h = exact_mse_human(rh, q_ws[T_DEFAULT])
        res_iso_dyn = minimize_scalar(
            lambda a: ((1.0 - a) ** (2 * T_DEFAULT)) * VAR_H
            + (MU_AI ** 2) * ((1.0 - (1.0 - a) ** T_DEFAULT) ** 2)
            + VAR_AI * (a * (1.0 - (1.0 - a) ** (2 * T_DEFAULT)) / (2.0 - a)),
            bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-8},
        )
        a_iso_dyn = float(res_iso_dyn.x)

        res_dyn = minimize_scalar(
            lambda w: exact_dynamic_error(1.0 - (1.0 - w) ** (1.0 / T_DEFAULT), 0.90, rh, q_ws, T_DEFAULT),
            bounds=(0.0, 0.999999), method="bounded", options={"xatol": 1e-9},
        )
        w_opt_dyn = float(res_dyn.x)
        a_opt_dyn = 1.0 - (1.0 - w_opt_dyn) ** (1.0 / T_DEFAULT)
        e_opt_dyn = float(res_dyn.fun)
        e_bench_dyn = exact_dynamic_error(a_iso_dyn, 0.90, rh, q_ws, T_DEFAULT)
        e_full_dyn = exact_dynamic_error(1.0, 0.90, rh, q_ws, T_DEFAULT)

        res_stat = minimize_scalar(
            lambda w: exact_static_error_from_W(1.0 - (1.0 - w) ** (1.0 / T_DEFAULT), 0.90, rh, W_ws, T_DEFAULT),
            bounds=(0.0, 0.999999), method="bounded", options={"xatol": 1e-9},
        )
        w_opt_stat = float(res_stat.x)
        a_opt_stat = 1.0 - (1.0 - w_opt_stat) ** (1.0 / T_DEFAULT)
        e_opt_stat = float(res_stat.fun)
        w_closed_stat = mse_h / (mse_h + MU_AI ** 2 + 0.90 * VAR_AI)

        a_step_stat = 1.0 - (1.0 - (VAR_H / (VAR_H + MU_AI ** 2 + VAR_AI))) ** (1.0 / T_DEFAULT)
        e_bench_stat = exact_static_error_from_W(a_step_stat, 0.90, rh, W_ws, T_DEFAULT)
        e_full_stat = exact_static_error_from_W(1.0, 0.90, rh, W_ws, T_DEFAULT)

        opt_summary[f"{rh:.2f}"] = {
            "mse_human": mse_h,
            "dyn": {
                "alpha_opt": a_opt_dyn, "w_cum_opt": w_opt_dyn, "err_opt": e_opt_dyn,
                "cut_pct": 100.0 * (1.0 - e_opt_dyn / mse_h),
                "r_overshoot_bench": e_bench_dyn / e_opt_dyn,
                "r_overshoot_full": e_full_dyn / e_opt_dyn,
            },
            "stat": {
                "alpha_opt": a_opt_stat, "w_cum_opt": w_opt_stat, "w_closed_stat": w_closed_stat,
                "err_opt": e_opt_stat, "cut_pct": 100.0 * (1.0 - e_opt_stat / mse_h),
                "r_overshoot_bench": e_bench_stat / e_opt_stat,
                "r_overshoot_full": e_full_stat / e_opt_stat,
            },
        }
        print(f"[Optima rho_h={rh:.2f}] MSE_h={mse_h:.2f} | Dyn: a*={a_opt_dyn:.3f}, w*={w_opt_dyn*100:.1f}%, "
              f"cut={100*(1-e_opt_dyn/mse_h):.1f}%, R={e_bench_dyn/e_opt_dyn:.2f} ({e_full_dyn/e_opt_dyn:.2f}) | "
              f"Stat: a*={a_opt_stat:.3f}, w*={w_opt_stat*100:.1f}%, cut={100*(1-e_opt_stat/mse_h):.1f}%, "
              f"R={e_bench_stat/e_opt_stat:.2f} ({e_full_stat/e_opt_stat:.2f})")

    # ---------------------------------------------------------------------------
    # EXPERIMENT 4: Dimensionless Sensitivity, Horizon Invariance, Fresh Graphs, HHI MC, AR(1)
    # ---------------------------------------------------------------------------
    print("\n[Experiment 4] Running Dimensionless Sensitivity, Fresh-Graph, HHI MC, and AR(1) Suite...")
    sens_data = {
        "noise_ratio": [], "bias_ratio": [], "horizon": [], "pop_size": [],
        "fresh_graphs": [], "hhi_mc": [], "ar1_persistence": [], "heavy_tail_median": {}
    }

    # 4a. Noise ratio
    for nr in [0.15, 4.0 / 15.0, 0.50, 0.80]:
        s_ai = nr * SIGMA_H
        m_ai = 0.50 * s_ai
        res_s = minimize_scalar(
            lambda w: exact_static_error_from_W(1.0 - (1.0 - w) ** (1.0 / 30.0), 0.90, 0.05, W_ws, 30, SIGMA_H, m_ai, s_ai),
            bounds=(0.0, 0.999999), method="bounded", options={"xatol": 1e-9},
        )
        a_opt_s = 1.0 - (1.0 - res_s.x) ** (1.0 / 30.0)
        a_iso_s = 1.0 - (1.0 - VAR_H / (VAR_H + m_ai**2 + s_ai**2)) ** (1.0 / 30.0)
        r_ov_s = exact_static_error_from_W(a_iso_s, 0.90, 0.05, W_ws, 30, SIGMA_H, m_ai, s_ai) / res_s.fun
        mse_h05 = exact_mse_human(0.05, q_ws[30])
        sens_data["noise_ratio"].append({
            "sigma_ai_over_h": nr, "sigma_ai": s_ai, "mu_ai": m_ai,
            "stat_alpha_opt": float(a_opt_s), "stat_w_cum_opt": float(res_s.x), "stat_err_opt": float(res_s.fun),
            "stat_cut_pct": float(100.0 * (1.0 - res_s.fun / mse_h05)), "stat_r_overshoot": float(r_ov_s),
        })

    # 4b. Bias ratio
    for br in [0.00, 0.25, 0.50, 1.00]:
        m_ai = br * SIGMA_AI
        res_s = minimize_scalar(
            lambda w: exact_static_error_from_W(1.0 - (1.0 - w) ** (1.0 / 30.0), 0.90, 0.05, W_ws, 30, SIGMA_H, m_ai, SIGMA_AI),
            bounds=(0.0, 0.999999), method="bounded", options={"xatol": 1e-9},
        )
        a_opt_s = 1.0 - (1.0 - res_s.x) ** (1.0 / 30.0)
        a_iso_s = 1.0 - (1.0 - VAR_H / (VAR_H + m_ai**2 + VAR_AI)) ** (1.0 / 30.0)
        r_ov_s = exact_static_error_from_W(a_iso_s, 0.90, 0.05, W_ws, 30, SIGMA_H, m_ai, SIGMA_AI) / res_s.fun
        mse_h05 = exact_mse_human(0.05, q_ws[30])
        sens_data["bias_ratio"].append({
            "mu_over_sigma": br, "mu_ai": m_ai,
            "stat_alpha_opt": float(a_opt_s), "stat_w_cum_opt": float(res_s.x), "stat_err_opt": float(res_s.fun),
            "stat_cut_pct": float(100.0 * (1.0 - res_s.fun / mse_h05)), "stat_r_overshoot": float(r_ov_s),
        })

    # 4c. Horizon invariance T in {10, 30, 60}
    for T_val in [10, 30, 60]:
        res_s_w = minimize_scalar(
            lambda w: exact_static_error_from_W(1.0 - (1.0 - w) ** (1.0 / T_val), 0.90, 0.05, W_ws, T_val),
            bounds=(0.0, 0.999999), method="bounded", options={"xatol": 1e-9},
        )
        w_opt_s = float(res_s_w.x)
        a_opt_s = 1.0 - (1.0 - w_opt_s) ** (1.0 / T_val)
        seed_idx += 1
        rng_h = np.random.default_rng(seed_idx * 10007)
        init_b = draw_human_priors(rng_h, W_ws.shape[0], 500, rho_h=0.05)
        errs_mc, _, _, _ = run_batched_degroot(W_ws, init_b, a_opt_s, 0.90, T_val, rng_h, static_ai=True)
        sens_data["horizon"].append({
            "T": T_val, "stat_alpha_opt": float(a_opt_s), "stat_w_cum_opt": float(w_opt_s),
            "stat_err_opt": float(res_s_w.fun),
            "stat_mc_mean": float(np.mean(errs_mc)), "stat_mc_sem": float(np.std(errs_mc, ddof=1) / np.sqrt(500)),
        })

    # 4d. Population size N
    for N_val in [200, 500, 1000, 2500]:
        G_n = generate_watts_strogatz_graph(N_val, k=6, p=0.1, seed=42)
        W_n = get_degroot_trust_matrix(G_n, self_weight=0.5)
        q_n = np.ones(N_val) / N_val
        q_norms_n = [float(np.sum(q_n ** 2))]
        for _ in range(30):
            q_n = q_n @ W_n
            q_norms_n.append(float(np.sum(q_n ** 2)))
        seed_idx += 1
        rng_n = np.random.default_rng(seed_idx * 10007)
        init_b = draw_human_priors(rng_n, N_val, 500, rho_h=0.0)
        errs_base, _, _, _ = run_batched_degroot(W_n, init_b, 0.0, 0.90, 30, rng_n, static_ai=False)
        errs_mono, _, _, _ = run_batched_degroot(W_n, init_b, 1.0, 0.90, 30, rng_n, static_ai=False)
        sens_data["pop_size"].append({
            "N": N_val, "base_theory": exact_dynamic_error(0.0, 0.90, 0.0, q_norms_n, 30),
            "base_mc_mean": float(np.mean(errs_base)), "base_mc_sem": float(np.std(errs_base, ddof=1) / np.sqrt(500)),
            "mono_theory": exact_dynamic_error(1.0, 0.90, 0.0, q_norms_n, 30),
            "mono_mc_mean": float(np.mean(errs_mono)), "mono_mc_sem": float(np.std(errs_mono, ddof=1) / np.sqrt(500)),
        })

    # 4e. Fresh-graph-per-trial validation (K = 300 fresh random graphs per condition at alpha in {0.0, 0.4, 1.0}, rho_AI=0.9)
    print("[Experiment 4e] Running fresh-graph-per-trial resampling check (K=300 graphs per topology/alpha)...", flush=True)
    K_FRESH = 300
    for top in top_names:
        for alpha_test in [0.0, 0.4, 1.0]:
            errs_fresh = []
            for g_idx in range(K_FRESH):
                seed_idx += 1
                rng_f = np.random.default_rng(seed_idx * 10007)
                g_seed = int(rng_f.integers(1, 2_000_000_000))
                if top == "watts_strogatz":
                    G_f = nx.watts_strogatz_graph(N_DEFAULT, 6, 0.1, seed=g_seed)
                elif top == "erdos_renyi":
                    G_f = nx.fast_gnp_random_graph(N_DEFAULT, 0.05, seed=g_seed)
                    if not nx.is_connected(G_f):
                        G_f = G_f.subgraph(max(nx.connected_components(G_f), key=len)).copy()
                else:
                    G_f = nx.barabasi_albert_graph(N_DEFAULT, 3, seed=g_seed)
                if alpha_test == 1.0:
                    init_b = draw_human_priors(rng_f, G_f.number_of_nodes(), 1, rho_h=0.0)
                    eta_s = rng_f.normal(0.0, SIGMA_AI, size=(1, 1))
                    eta_i = rng_f.normal(0.0, SIGMA_AI, size=(G_f.number_of_nodes(), 1))
                    ai = TRUTH + MU_AI + np.sqrt(0.90) * eta_s + np.sqrt(0.10) * eta_i
                    e_f = np.array([(float(np.mean(ai)) - TRUTH) ** 2])
                else:
                    nn_f = G_f.number_of_nodes()
                    A_sp = nx.to_scipy_sparse_array(G_f, format="csr", dtype=np.float64)
                    deg_f = np.asarray(A_sp.sum(axis=1)).ravel()
                    init_b = draw_human_priors(rng_f, nn_f, 1, rho_h=0.0)
                    b_vec = init_b[:, 0].copy()
                    for _ in range(T_DEFAULT):
                        nbr_avg = A_sp.dot(b_vec) / deg_f
                        b_soc = 0.5 * b_vec + 0.5 * nbr_avg
                        if alpha_test > 0.0:
                            eta_s = rng_f.normal(0.0, SIGMA_AI)
                            eta_i = rng_f.normal(0.0, SIGMA_AI, size=nn_f)
                            ai_vec = TRUTH + MU_AI + np.sqrt(0.90) * eta_s + np.sqrt(0.10) * eta_i
                            b_vec = (1.0 - alpha_test) * b_soc + alpha_test * ai_vec
                        else:
                            b_vec = b_soc
                    e_f = np.array([(float(np.mean(b_vec)) - TRUTH) ** 2])
                errs_fresh.append(float(e_f[0]))
            m_f = float(np.mean(errs_fresh))
            s_f = float(np.std(errs_fresh, ddof=1) / np.sqrt(K_FRESH))
            ref_rho = "0.0" if alpha_test == 0.0 else "0.9"
            fixed_ref = exp1_data[ref_rho][f"{alpha_test:.1f}"]["topologies"][top]["mean_error"]
            sens_data["fresh_graphs"].append({
                "topology": top, "alpha": alpha_test, "K": K_FRESH,
                "fresh_mean": m_f, "fresh_sem": s_f, "fixed_seed_mean": fixed_ref,
            })
            print(f"  Fresh graphs [{top}, a={alpha_test:.1f}]: fresh={m_f:.3f}+-{s_f:.3f} vs fixed={fixed_ref:.3f}", flush=True)

    # 4f. HHI Random Vendor Assignment Monte Carlo (K = 1,000 runs at alpha=1.0, rho_between=0.50, rho_within=0.90)
    print("[Experiment 4f] Running HHI random vendor assignment Monte Carlo check (K=1,000)...")
    hhi_scenarios = [
        ("Equal Duopoly (M=2)", [0.5, 0.5]),
        ("Equal Triopoly (M=3)", [1/3, 1/3, 1/3]),
        ("Asymmetric Triopoly (60/25/15)", [0.60, 0.25, 0.15]),
        ("Equal 5-Vendor (M=5)", [0.2]*5),
    ]
    rho_w, rho_b = 0.90, 0.50
    for label, shares_list in hhi_scenarios:
        shares = np.array(shares_list, dtype=np.float64)
        M_v = len(shares)
        hhi_val = float(np.sum(shares ** 2))
        rho_eff_th = rho_b + (rho_w - rho_b) * hhi_val
        e_coll_th = (MU_AI ** 2) + VAR_AI * (1.0 / N_DEFAULT + ((N_DEFAULT - 1.0) / N_DEFAULT) * rho_eff_th)
        seed_idx += 1
        rng_v = np.random.default_rng(seed_idx * 10007)
        errs_hhi = []
        for _ in range(K_TRIALS):
            vendors = rng_v.choice(M_v, size=N_DEFAULT, p=shares)
            eta_ind = rng_v.normal(0.0, SIGMA_AI)
            eta_vend = rng_v.normal(0.0, SIGMA_AI, size=M_v)
            eta_indiv = rng_v.normal(0.0, SIGMA_AI, size=N_DEFAULT)
            ai_vec = (TRUTH + MU_AI + np.sqrt(rho_b) * eta_ind
                      + np.sqrt(rho_w - rho_b) * eta_vend[vendors]
                      + np.sqrt(1.0 - rho_w) * eta_indiv)
            errs_hhi.append(float((np.mean(ai_vec) - TRUTH) ** 2))
        m_h = float(np.mean(errs_hhi))
        s_h = float(np.std(errs_hhi, ddof=1) / np.sqrt(K_TRIALS))
        sens_data["hhi_mc"].append({
            "label": label, "hhi": hhi_val, "rho_eff": rho_eff_th,
            "theory_error": e_coll_th, "mc_mean": m_h, "mc_sem": s_h,
        })
        print(f"  HHI MC [{label}, HHI={hhi_val:.3f}]: MC={m_h:.3f}+-{s_h:.3f} vs theory={e_coll_th:.3f}")

    # 4g. AR(1) temporal persistence & Heavy-tail Student-t / Median aggregator robustness (WS-42, rho_AI=0.90, rho_h=0.0, alpha=0.10)
    print("[Experiment 4g] Running AR(1) persistence and heavy-tail/median checks...")
    for phi_val in [0.0, 0.50, 0.80, 0.95, 1.0]:
        seed_idx += 1
        rng_ar = np.random.default_rng(seed_idx * 10007)
        init_b = draw_human_priors(rng_ar, W_ws.shape[0], 500, rho_h=0.0)
        errs_ar, _, _, _ = run_batched_degroot(W_ws, init_b, 0.10, 0.90, T_DEFAULT, rng_ar, phi_ar1=phi_val)
        th_ar = exact_ar1_error(0.10, 0.90, 0.0, phi_val, q_ws, T_DEFAULT)
        sens_data["ar1_persistence"].append({
            "phi": phi_val, "mc_mean": float(np.mean(errs_ar)), "mc_sem": float(np.std(errs_ar, ddof=1) / np.sqrt(500)), "theory": th_ar,
        })
        print(f"  AR(1) [phi={phi_val:.2f}, alpha=0.10]: MC={np.mean(errs_ar):.3f}+-{np.std(errs_ar, ddof=1)/np.sqrt(500):.3f} | th={th_ar:.3f}")

    K_HT = 2000
    seed_idx += 1
    rng_ht = np.random.default_rng(seed_idx * 10007)
    init_ht = draw_human_priors(rng_ht, W_ws.shape[0], K_HT, rho_h=0.0)
    e_t_mean, _, _, e_t_med = run_batched_degroot(W_ws, init_ht, 1.0, 0.90, T_DEFAULT, rng_ht, student_t_df=4.0)
    seed_idx += 1
    rng_gm = np.random.default_rng(seed_idx * 10007)
    init_gm = draw_human_priors(rng_gm, W_ws.shape[0], K_HT, rho_h=0.0)
    e_g_mean, _, _, e_g_med = run_batched_degroot(W_ws, init_gm, 1.0, 0.90, T_DEFAULT, rng_gm, student_t_df=None)
    boot_g_med = [float(np.median(rng_gm.choice(e_g_med, size=K_HT, replace=True))) for _ in range(1000)]
    boot_t_med = [float(np.median(rng_ht.choice(e_t_med, size=K_HT, replace=True))) for _ in range(1000)]
    sens_data["heavy_tail_median"] = {
        "K": K_HT,
        "gaussian_mean": float(np.mean(e_g_mean)), "gaussian_mean_sem": float(np.std(e_g_mean, ddof=1)/np.sqrt(K_HT)),
        "gaussian_median": float(np.mean(e_g_med)), "gaussian_median_sem": float(np.std(e_g_med, ddof=1)/np.sqrt(K_HT)),
        "gaussian_medse": float(np.median(e_g_med)), "gaussian_medse_sem": float(np.std(boot_g_med, ddof=1)),
        "student_t4_mean": float(np.mean(e_t_mean)), "student_t4_mean_sem": float(np.std(e_t_mean, ddof=1)/np.sqrt(K_HT)),
        "student_t4_median": float(np.mean(e_t_med)), "student_t4_median_sem": float(np.std(e_t_med, ddof=1)/np.sqrt(K_HT)),
        "student_t4_medse": float(np.median(e_t_med)), "student_t4_medse_sem": float(np.std(boot_t_med, ddof=1)),
    }
    print("  Heavy-tail/Median checks (alpha=1.0, rho_AI=0.90):", sens_data["heavy_tail_median"])

    # ---------------------------------------------------------------------------
    # Save Unified Master JSON
    # ---------------------------------------------------------------------------
    master_out = {
        "metadata": {
            "N": N_DEFAULT, "T": T_DEFAULT, "K_trials": K_TRIALS,
            "graph_seeds": {"ws": 42, "er": 43, "ba": 42},
            "pi_sq_sums": pi_sq_sums,
            "q30_norm_sq": {k: v[30] for k, v in q_norms.items()},
            "lambda2": lambda2_vals,
            "chi2_30": {"stat": chi2_30, "df": 30, "p": p_30},
            "chi2_18": {"stat": chi2_18, "df": 18, "p": p_18},
            "total_runs": {
                "exp1": 99000, "exp2": 140000, "exp3_iterations": 20000, "exp3_arms": 40000,
                "exp4_horizon": 1500, "exp4_pop": 4000, "exp4_fresh": 2700, "exp4_hhi": 4000,
                "exp4_ar1_ht": 6500, "exp4_total": 18700,
                "grand_total_runs": 99000 + 140000 + 40000 + 1500 + 4000 + 2700 + 4000 + 6500,
            }
        },
        "exp1_parameter_sweep": exp1_data,
        "per_top_escalation": per_top_escalation,
        "exp2_human_correlation": exp2_data,
        "exp3_static_vs_dynamic": exp3_data,
        "opt_summary": opt_summary,
        "exp4_sensitivity": sens_data,
    }

    with open(DATA_DIR / "master_simulation_summary.json", "w") as f:
        json.dump(master_out, f, indent=2)
    print(f"\nSaved unified summary to {DATA_DIR / 'master_simulation_summary.json'}")


    return master_out

if "--figs-only" in sys.argv:
    with open(DATA_DIR / "master_simulation_summary.json") as f:
        master_out = json.load(f)
    print(f"Loaded precomputed {DATA_DIR / 'master_simulation_summary.json'} (--figs-only)")
else:
    master_out = run_all_simulations()

exp1_data = master_out["exp1_parameter_sweep"]
per_top_escalation = master_out["per_top_escalation"]
exp2_data = master_out["exp2_human_correlation"]
exp3_data = master_out["exp3_static_vs_dynamic"]
opt_summary = master_out["opt_summary"]
sens_data = master_out["exp4_sensitivity"]
# ---------------------------------------------------------------------------
# GENERATE ALL 6 PUBLICATION FIGURES (300 DPI, Column-Width Legible, Grayscale-Safe)
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.8,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

alphas_curve = np.linspace(0.0, 1.0, 250)
q_avg_curve = np.mean([q_norms[top] for top in top_names], axis=0)

# Okabe-Ito + grayscale luminance-separated styles + distinct linestyles/markers
top_styles = {
    "watts_strogatz": ("#0072B2", "o", "-", "Watts-Strogatz"),
    "erdos_renyi": ("#009E73", "s", "--", "Erdős-Rényi"),
    "barabasi_albert": ("#D55E00", "^", ":", "Barabási-Albert"),
}

# FIGURE 1: 3-Panel Phase Transition (Double-column width: 12.2 x 3.9 in)
print("\n[Figure 1] Rendering 3-Panel Phase Transition...")
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=300, sharey=True)
panels_fig1 = [
    ("0.0", 0.00, r"(a) Polyculture ($\rho_{\mathrm{AI}} = 0.00$)", axes[0]),
    ("0.5", 0.50, r"(b) Multi-Model ($\rho_{\mathrm{AI}} = 0.50$)", axes[1]),
    ("0.9", 0.90, r"(c) Monopoly ($\rho_{\mathrm{AI}} = 0.90$)", axes[2]),
]
for rho_key, rho_val, title, ax in panels_fig1:
    th_vals = [exact_dynamic_error(a, rho_val, 0.0, q_avg_curve, T_DEFAULT) for a in alphas_curve]
    ax.plot(alphas_curve, th_vals, "k--", linewidth=1.8, label="Analytical Eq. (11)", zorder=3)
    for top, (col, mrk, ls, lbl) in top_styles.items():
        y_pts = [exp1_data[rho_key][f"{a:.1f}"]["topologies"][top]["mean_error"] for a in all_alphas]
        y_err = [exp1_data[rho_key][f"{a:.1f}"]["topologies"][top]["sem_error"] for a in all_alphas]
        ax.errorbar(all_alphas, y_pts, yerr=y_err, fmt=mrk, color=col, ecolor=col, elinewidth=1.0,
                    capsize=2.5, markersize=4.8, label=lbl, zorder=4, alpha=0.92)
    ax.set_title(title, fontweight="bold", pad=7)
    ax.set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.6, 22.0)
    ax.grid(True, linestyle=":", alpha=0.65)
    if ax == axes[0]:
        ax.set_ylabel(r"Collective MSE $(c(T) - \theta)^2$")
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left")

plt.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d / "fig1_collective_error_phase_transition.png", bbox_inches="tight")
plt.close(fig)

# FIGURE 2: Belief Variance Dispersion (2x1 stacked single-column: 5.2 x 4.8 in -> huge crisp fonts at 3.35 in!)
print("[Figure 2] Rendering Single-Column Stacked Belief Variance Dispersion...")
fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.8), dpi=300, sharex=True)
var_panels = [
    ("0.9", 0.90, r"(a) Monopoly Monoculture ($\rho_{\mathrm{AI}} = 0.90$)", axes[0]),
    ("0.5", 0.50, r"(b) Correlated Multi-Model ($\rho_{\mathrm{AI}} = 0.50$)", axes[1]),
]
for rho_key, rho_val, title, ax in var_panels:
    for top, (col, mrk, ls, lbl) in top_styles.items():
        y_div = [exp1_data[rho_key][f"{a:.1f}"]["topologies"][top]["mean_diversity"] for a in all_alphas]
        ax.plot(all_alphas, y_div, linestyle=ls, marker=mrk, color=col, linewidth=1.8, markersize=5.0, label=lbl)
    asymp = (1.0 - rho_val) * VAR_AI
    ax.axhline(asymp, color="black", linestyle="-.", linewidth=1.3, label=f"Limit = {asymp:.1f}")
    ax.set_title(title, fontweight="bold", pad=5)
    ax.set_ylabel(r"Belief Variance $\mathrm{Diversity}(T)$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.5, 11.0 if rho_val == 0.50 else 3.0 if rho_val == 0.90 else 18.0)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, ncol=2, loc="upper left", fontsize=9.0)
axes[1].set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
plt.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d / "fig2_belief_variance_dispersion.png", bbox_inches="tight")
plt.close(fig)

# FIGURE 3: Inside-the-Network Average Individual Error vs Collective Error vs Diversity (2x1 stacked single-column: 5.4 x 5.1 in)
print("[Figure 3] Rendering Inside-Network Individual vs. Collective Error...")
fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.1), dpi=300, sharex=True)
ind_configs = [
    ("0.00", 0.00, r"(a) Uncorrelated Human Priors ($\rho_h = 0.00$, WS)", axes[0], 26.0),
    ("0.20", 0.20, r"(b) Positively Correlated Crowd ($\rho_h = 0.20$, WS)", axes[1], 56.0),
]
for rh_key, rh_val, title, ax, ymax in ind_configs:
    x_pts = fine_alphas
    y_ind = [exp2_data[rh_key][f"{a:.2f}"]["mean_indiv_error"] for a in x_pts]
    e_ind = [exp2_data[rh_key][f"{a:.2f}"]["sem_indiv_error"] for a in x_pts]
    y_col = [exp2_data[rh_key][f"{a:.2f}"]["mean_error"] for a in x_pts]
    e_col = [exp2_data[rh_key][f"{a:.2f}"]["sem_error"] for a in x_pts]
    y_div = [exp2_data[rh_key][f"{a:.2f}"]["mean_diversity"] for a in x_pts]

    th_col = [exact_dynamic_error(float(a), 0.90, rh_val, q_ws, T_DEFAULT) for a in alphas_curve]
    th_div = [exact_dynamic_diversity(float(a), 0.90, rh_val, tr_ws, N_DEFAULT, T_DEFAULT) for a in alphas_curve]
    th_ind = [c + d for c, d in zip(th_col, th_div)]

    ax.plot(alphas_curve, th_ind, color="#0072B2", ls="-", lw=2.0, label=r"Inside-Network Avg. Indiv. Error")
    ax.errorbar(x_pts, y_ind, yerr=e_ind, fmt="o", color="#0072B2", markersize=3.8, capsize=2, alpha=0.85)
    ax.plot(alphas_curve, th_col, color="#D55E00", ls="--", lw=2.0, label=r"Collective Crowd Error $(c(T)-\theta)^2$")
    ax.errorbar(x_pts, y_col, yerr=e_col, fmt="s", color="#D55E00", markersize=3.8, capsize=2, alpha=0.85)
    ax.plot(alphas_curve, th_div, color="#444444", ls=":", lw=1.6, label=r"Intra-Crowd Diversity (Gap)")

    # Isolated AI benchmark line (static 18.37 / single-query 20.0, dynamic 4.89)
    ax.axhline(4.89, color="#009E73", ls="-.", lw=1.3, label=r"Isolated AI-Assisted User (Dyn. = 4.89)")
    ax.set_title(title, fontweight="bold", pad=5)
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.8, ymax)
    ax.grid(True, linestyle=":", alpha=0.65)
    if ax == axes[0]:
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8, loc="upper left")
axes[1].set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
axes[1].text(0.98, 0.88, r"(Isolated unassisted human = 225.0)", transform=axes[1].transAxes,
             ha="right", va="top", fontsize=8.8, style="italic",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.92))
plt.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d / "fig3_individual_vs_collective_error.png", bbox_inches="tight")
plt.close(fig)

# FIGURE 4: Extended Human Correlation Trade-Off (Double-column 2-panel: below crossover vs empirical 0.10-0.50!)
print("[Figure 4] Rendering Extended Human Correlation Trade-Off (0.00 to 0.50)...")
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)
alphas_dense = np.unique(np.concatenate([np.linspace(0.0, 0.16, 150), np.linspace(0.16, 1.0, 150)]))

# Panel A: Below & near crossover (rho_h in {0.00, 0.02, 0.05, 0.10})
ax = axes[0]
low_configs = [
    ("0.00", 0.00, "#0072B2", "o", "-", r"$\rho_h = 0.00$"),
    ("0.02", 0.02, "#009E73", "s", "--", r"$\rho_h = 0.02$"),
    ("0.05", 0.05, "#E69F00", "^", "-.", r"$\rho_h = 0.05$"),
    ("0.10", 0.10, "#D55E00", "D", ":", r"$\rho_h = 0.10$"),
]
for rh_key, rh_val, col, mrk, ls, lbl in low_configs:
    th_c = [exact_dynamic_error(float(a), 0.90, rh_val, q_ws, T_DEFAULT) for a in alphas_dense]
    ax.plot(alphas_dense, th_c, color=col, ls=ls, lw=2.0, label=lbl, zorder=3)
    y_pts = [exp2_data[rh_key][f"{a:.2f}"]["mean_error"] for a in fine_alphas]
    y_err = [exp2_data[rh_key][f"{a:.2f}"]["sem_error"] for a in fine_alphas]
    ax.errorbar(fine_alphas, y_pts, yerr=y_err, fmt=mrk, color=col, markersize=3.5, capsize=1.8, zorder=4, alpha=0.85)
    if rh_val > 0.0:
        mi = int(np.argmin(th_c))
        ax.scatter([alphas_dense[mi]], [th_c[mi]], color=col, edgecolor="black", s=55, zorder=6)

ax.axhline(18.40, color="#333333", ls="--", lw=1.2, label=r"Monoculture Ceiling (18.40)")
ax.set_title(r"(a) Near-Crossover Regimes ($\rho_h \leq 0.10$, $\rho_h^* \approx 8.1\%$)", fontweight="bold")
ax.set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
ax.set_ylabel(r"Collective Squared Error $(c(T) - \theta)^2$")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.5, 26.2)
ax.grid(True, ls=":", alpha=0.6)
ax.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper right", ncol=2)

# Zoom inset inside Panel A lower right
axins = ax.inset_axes([0.48, 0.09, 0.48, 0.45])
fine_zoom_alphas = np.linspace(0.0, 0.12, 120)
fine_mc_x = [a for a in fine_alphas if a <= 0.11]
for rh_key, rh_val, col, mrk, ls, _ in low_configs:
    th_z = [exact_dynamic_error(float(a), 0.90, rh_val, q_ws, T_DEFAULT) for a in fine_zoom_alphas]
    axins.plot(fine_zoom_alphas, th_z, color=col, ls=ls, lw=1.7)
    axins.errorbar(fine_mc_x, [exp2_data[rh_key][f"{a:.2f}"]["mean_error"] for a in fine_mc_x],
                   yerr=[exp2_data[rh_key][f"{a:.2f}"]["sem_error"] for a in fine_mc_x],
                   fmt=mrk, color=col, markersize=3.2, capsize=1.5, alpha=0.9)
    if rh_val > 0.0:
        mi = int(np.argmin(th_z))
        axins.scatter([fine_zoom_alphas[mi]], [th_z[mi]], color=col, edgecolor="black", s=40, zorder=6)
axins.set_xlim(-0.004, 0.115)
axins.set_ylim(-0.4, 14.0)
axins.text(0.96, 0.92, r"Zoom: $\alpha \in [0, 0.11]$", transform=axins.transAxes,
           ha="right", va="top", fontsize=8.2, fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.92))
axins.tick_params(labelsize=8.0)
axins.grid(True, ls=":", alpha=0.55)
mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="0.45", lw=0.8, ls="--")

# Panel B: Empirical high-correlation crowds (rho_h in {0.10, 0.20, 0.35, 0.50})
ax = axes[1]
high_configs = [
    ("0.10", 0.10, "#0072B2", "D", ":", r"$\rho_h = 0.10$"),
    ("0.20", 0.20, "#009E73", "o", "-.", r"$\rho_h = 0.20$"),
    ("0.35", 0.35, "#CC79A7", "s", "--", r"$\rho_h = 0.35$"),
    ("0.50", 0.50, "#D55E00", "^", "-", r"$\rho_h = 0.50$"),
]
for rh_key, rh_val, col, mrk, ls, lbl in high_configs:
    th_c = [exact_dynamic_error(float(a), 0.90, rh_val, q_ws, T_DEFAULT) for a in alphas_dense]
    ax.plot(alphas_dense, th_c, color=col, ls=ls, lw=2.0, label=lbl, zorder=3)
    y_pts = [exp2_data[rh_key][f"{a:.2f}"]["mean_error"] for a in fine_alphas]
    y_err = [exp2_data[rh_key][f"{a:.2f}"]["sem_error"] for a in fine_alphas]
    ax.errorbar(fine_alphas, y_pts, yerr=y_err, fmt=mrk, color=col, markersize=3.5, capsize=1.8, zorder=4, alpha=0.85)
    mi = int(np.argmin(th_c))
    ax.scatter([alphas_dense[mi]], [th_c[mi]], color=col, edgecolor="black", s=55, zorder=6)

ax.axhline(18.40, color="#333333", ls="--", lw=1.2, label=r"Monoculture Ceiling (18.40)")
ax.set_title(r"(b) Positively Correlated Crowds ($\rho_h \in [0.10, 0.50]$)", fontweight="bold")
ax.set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
ax.set_ylabel(r"Collective Squared Error $(c(T) - \theta)^2$")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-2.0, 122.0)
ax.grid(True, ls=":", alpha=0.6)
ax.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper right")

plt.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d / "fig4_optimal_reliance_tradeoff.png", bbox_inches="tight")
plt.close(fig)

# FIGURE 5: Static vs. Dynamic Persistence (Single-column legible: 5.5 x 4.2 in)
print("[Figure 5] Rendering Static vs. Dynamic Persistence...")
fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=300)
stat_c = [exact_static_error_from_W(float(a), 0.90, 0.0, W_ws, T_DEFAULT) for a in alphas_dense]
dyn_c = [exact_dynamic_error(float(a), 0.90, 0.0, q_ws, T_DEFAULT) for a in alphas_dense]

ax.plot(alphas_dense, stat_c, color="#D55E00", ls="-", lw=2.1, label="Static Persistence Theory", zorder=3)
ax.plot(alphas_dense, dyn_c, color="#0072B2", ls="--", lw=2.1, label="Dynamic Context Theory", zorder=3)

ax.errorbar(fine_alphas, [exp3_data["static"][f"{a:.2f}"]["mean"] for a in fine_alphas],
            yerr=[exp3_data["static"][f"{a:.2f}"]["sem"] for a in fine_alphas],
            fmt="s", color="#D55E00", capsize=2.0, markersize=4.0, label="Static MC ($K=1,000$)", zorder=4)
ax.errorbar(fine_alphas, [exp3_data["dynamic"][f"{a:.2f}"]["mean"] for a in fine_alphas],
            yerr=[exp3_data["dynamic"][f"{a:.2f}"]["sem"] for a in fine_alphas],
            fmt="o", color="#0072B2", capsize=2.0, markersize=4.0, label="Dynamic MC ($K=1,000$)", zorder=4)

ax.axhline(18.40, color="#333333", ls=":", lw=1.3, label="Ceiling (18.40)")
ax.set_title(r"Dynamic vs. Static Advice Persistence ($\rho_{\mathrm{AI}}=0.90, \rho_h=0$)", fontweight="bold", pad=54)
ax.set_xlabel(r"Per-Step Algorithmic Reliance ($\alpha$)")
ax.set_ylabel(r"Collective Squared Error $(c(T) - \theta)^2$")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.6, 22.0)
ax.grid(True, ls=":", alpha=0.6)
ax.legend(frameon=True, facecolor="white", framealpha=0.96, fontsize=8.4, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

axins5 = ax.inset_axes([0.18, 0.51, 0.36, 0.28])
z_a = np.linspace(0.0, 0.13, 120)
axins5.plot(z_a, [exact_static_error_from_W(float(a), 0.90, 0.0, W_ws, T_DEFAULT) for a in z_a], color="#D55E00", ls="-", lw=1.8)
axins5.plot(z_a, [exact_dynamic_error(float(a), 0.90, 0.0, q_ws, T_DEFAULT) for a in z_a], color="#0072B2", ls="--", lw=1.8)
axins5.errorbar(fine_mc_x, [exp3_data["static"][f"{a:.2f}"]["mean"] for a in fine_mc_x],
                yerr=[exp3_data["static"][f"{a:.2f}"]["sem"] for a in fine_mc_x],
                fmt="s", color="#D55E00", markersize=3.2, capsize=1.5, lw=0.8)
axins5.errorbar(fine_mc_x, [exp3_data["dynamic"][f"{a:.2f}"]["mean"] for a in fine_mc_x],
                yerr=[exp3_data["dynamic"][f"{a:.2f}"]["sem"] for a in fine_mc_x],
                fmt="o", color="#0072B2", markersize=3.2, capsize=1.5, lw=0.8)
axins5.set_xlim(-0.004, 0.115)
axins5.set_ylim(-0.5, 19.5)
axins5.set_xticks([0.00, 0.05, 0.10])
axins5.text(0.96, 0.42, r"Zoom: $\alpha \in [0, 0.11]$", transform=axins5.transAxes,
            ha="right", va="center", fontsize=7.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.94))
axins5.tick_params(labelsize=8.0)
axins5.grid(True, ls=":", alpha=0.55)

fig.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.14)
for d in FIG_DIRS:
    fig.savefig(d / "fig5_static_vs_dynamic_persistence.png", bbox_inches="tight")
plt.close(fig)

# FIGURE 6: Dimensionless Sensitivity & Horizon Invariance (Double-column 12.2 x 3.9 in, grayscale-safe cividis + contours)
print("[Figure 6] Rendering Dimensionless Sensitivity & Horizon Invariance...")
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=300)

# Panel A: Noise-ratio sensitivity
ax = axes[0]
w_grid = np.linspace(0.0, 1.0, 200)
mse_h05 = exact_mse_human(0.05, q_ws[30])
nr_styles = [
    (0.15, "#0072B2", "-", "o"),
    (4.0 / 15.0, "#009E73", "--", "s"),
    (0.50, "#E69F00", "-.", "^"),
    (0.80, "#D55E00", ":", "D"),
]
for nr, col, ls, mrk in nr_styles:
    s_ai = nr * SIGMA_H
    m_ai = 0.50 * s_ai
    ceil = m_ai**2 + 0.90 * (s_ai**2)
    norm_e = (((1.0 - w_grid)**2) * mse_h05 + (w_grid**2) * ceil) / mse_h05
    lbl_nr = rf"$\sigma_{{\mathrm{{AI}}}}/\sigma_h = {nr:.3f}$" if abs(nr - 4.0/15.0) < 1e-6 else rf"$\sigma_{{\mathrm{{AI}}}}/\sigma_h = {nr:.2f}$"
    ax.plot(w_grid * 100.0, norm_e, color=col, ls=ls, lw=2.0, label=lbl_nr)
    w_opt = mse_h05 / (mse_h05 + ceil)
    ax.scatter([w_opt * 100.0], [(mse_h05 * ceil / (mse_h05 + ceil)) / mse_h05], color=col, marker=mrk, edgecolor="black", s=50, zorder=5)
ax.axhline(1.0, color="#444444", ls="--", lw=1.1, label="Unassisted (= 1.0)")
ax.set_title(r"(a) Noise-Ratio Sensitivity ($\rho_h=0.05$)", fontweight="bold")
ax.set_xlabel(r"Cumulative Reliance $w_{\mathrm{cum}}$ (%)")
ax.set_ylabel(r"Normalized MSE ($E / \mathrm{MSE}_{\mathrm{human}}$)")
ax.set_ylim(0.0, 3.2)
ax.legend(frameon=True, facecolor="white", fontsize=8.4, loc="upper left")
ax.grid(True, ls=":", alpha=0.6)

# Panel B: Horizon invariance
ax = axes[1]
T_vals = np.array([row["T"] for row in sens_data["horizon"]])
w_vals = np.array([row["stat_w_cum_opt"] * 100.0 for row in sens_data["horizon"]])
a_vals = np.array([row["stat_alpha_opt"] * 100.0 for row in sens_data["horizon"]])
ax.plot(T_vals, w_vals, "o-", color="#0072B2", lw=2.2, markersize=6.5, label=r"Cumulative $w_{\mathrm{cum}}^*$ (%) [Inv.]")
ax.plot(T_vals, a_vals, "s--", color="#D55E00", lw=2.0, markersize=6.5, label=r"Per-Step $\alpha^*$ (%) [$\propto 1/T$]")
for tv, wv, av in zip(T_vals, w_vals, a_vals):
    ax.annotate(f"{wv:.1f}%", (tv, wv + 2.3), ha="center", fontsize=8.8, color="#0072B2", fontweight="bold")
    ax.annotate(f"{av:.2f}%", (tv, av + 2.3), ha="center", fontsize=8.8, color="#D55E00", fontweight="bold")
ax.set_title(r"(b) Horizon Invariance ($T \in \{10, 30, 60\}$)", fontweight="bold")
ax.set_xlabel(r"Deliberation Horizon $T$ (Rounds)")
ax.set_ylabel("Optimal Reliance Weight (%)")
ax.set_ylim(0.0, 50.0)
ax.set_xticks([10, 30, 60])
ax.legend(frameon=True, facecolor="white", fontsize=8.4, loc="center right")
ax.grid(True, ls=":", alpha=0.6)

# Panel C: Overshoot Ratio surface in grayscale-safe cividis + contours
ax = axes[2]
nr_grid = np.linspace(0.15, 0.70, 40)
br_grid = np.linspace(0.00, 1.00, 40)
R_mat = np.zeros((len(br_grid), len(nr_grid)))
for i, br in enumerate(br_grid):
    for j, nr in enumerate(nr_grid):
        s_ai = nr * SIGMA_H
        m_ai = br * s_ai
        c_coll = m_ai**2 + 0.90 * (s_ai**2)
        c_ind = m_ai**2 + (s_ai**2)
        w_iso = VAR_H / (VAR_H + c_ind)
        w_opt = mse_h05 / (mse_h05 + c_coll)
        e_iso = ((1.0 - w_iso)**2) * mse_h05 + (w_iso**2) * c_coll
        e_opt = ((1.0 - w_opt)**2) * mse_h05 + (w_opt**2) * c_coll
        R_mat[i, j] = e_iso / e_opt

im = ax.imshow(R_mat, origin="lower", aspect="auto", cmap="cividis",
               extent=[nr_grid[0], nr_grid[-1], br_grid[0], br_grid[-1]])
NR_MESH, BR_MESH = np.meshgrid(nr_grid, br_grid)
cs = ax.contour(NR_MESH, BR_MESH, R_mat, levels=[1.5, 2.0, 3.0, 4.0], colors="white", linewidths=1.0, linestyles="--")
ax.clabel(cs, inline=True, fontsize=8.2, fmt=lambda v: f"{v:.1f}x")
cbar = plt.colorbar(im, ax=ax)
cbar.set_label(r"Overshoot Ratio $\mathcal{R}_{\mathrm{overshoot}}$", fontsize=9.8)
ax.scatter([4.0 / 15.0], [2.0 / 4.0], color="#D55E00", edgecolor="white", s=75, zorder=5, label="Baseline Setup")
ax.set_title(r"(c) Overshoot Surface ($\rho_h=0.05$)", fontweight="bold")
ax.set_xlabel(r"Noise Ratio $\sigma_{\mathrm{AI}} / \sigma_h$")
ax.set_ylabel(r"Bias-to-Noise Ratio $\mu_{\mathrm{AI}} / \sigma_{\mathrm{AI}}$")
ax.legend(frameon=True, facecolor="white", fontsize=8.4, loc="upper right")

plt.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d / "fig6_sensitivity_horizon_invariance.png", bbox_inches="tight")
plt.close(fig)

print(f"\n=== ALL PIPELINE TASKS COMPLETE IN {time.time() - t_start:.2f}s ===")
