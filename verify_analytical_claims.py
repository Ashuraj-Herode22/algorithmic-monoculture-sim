"""
Verifies the closed-form (analytical-only) claims of the manuscript against the
exact finite-time formulas, with no Monte Carlo involved (runs in ~15 s).

Usage (from the repository root):   python verify_analytical_claims.py

Each line prints PASS/FAIL against the number quoted in the paper; the script
exits with status 1 if any check fails. The formulas below mirror
exact_mse_human / exact_dynamic_error / exact_static_error_from_W in
reproduce_all.py (copied here so this file can be run on its own).
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.networks import (  # noqa: E402
    generate_watts_strogatz_graph,
    generate_barabasi_albert_graph,
    get_degroot_trust_matrix,
)

N, T = 1000, 30
SIG_H2, MU, SIG_AI2, RHO_AI = 225.0, 2.0, 16.0, 0.90


def mse_human(rho_h, q_T):                       # Eq. (14)
    return SIG_H2 * (rho_h + (1.0 - rho_h) * q_T)


def e_dyn(alpha, rho_h, q):                      # Eq. (8)-(9)
    w = 1 - (1 - alpha) ** T
    out = (1 - alpha) ** (2 * T) * mse_human(rho_h, q[T])
    if alpha == 0:
        return mse_human(rho_h, q[T])
    out += MU**2 * w**2
    out += alpha * (1 - (1 - alpha) ** (2 * T)) / (2 - alpha) * RHO_AI * SIG_AI2
    out += alpha**2 * (1 - RHO_AI) * SIG_AI2 * sum((1 - alpha) ** (2 * k) * q[k] for k in range(T))
    return out


def e_stat(alpha, rho_h, W):                     # Eq. (10)-(11)
    n = W.shape[0]
    qv, v = np.ones(n) / n, np.zeros(n)
    for k in range(T):
        v += alpha * (1 - alpha) ** k * qv
        qv = qv @ W
    w = 1 - (1 - alpha) ** T
    return ((1 - alpha) ** (2 * T) * mse_human(rho_h, float(qv @ qv))
            + w**2 * (MU**2 + RHO_AI * SIG_AI2) + (1 - RHO_AI) * SIG_AI2 * float(v @ v))


def q_sequence(W, K=T + 1):
    q = np.ones(W.shape[0]) / W.shape[0]
    out = [float(q @ q)]
    for _ in range(K - 1):
        q = q @ W
        out.append(float(q @ q))
    return out


# ---- topologies exactly as in reproduce_all.py (seeds WS 42, ER 43, BA 42) ----
G = {"ws": generate_watts_strogatz_graph(N, k=6, p=0.1, seed=42),
     "er": nx.erdos_renyi_graph(N, p=0.05, seed=43),
     "ba": generate_barabasi_albert_graph(N, m=3, seed=42)}
if not nx.is_connected(G["er"]):
    G["er"] = G["er"].subgraph(max(nx.connected_components(G["er"]), key=len)).copy()
W = {k: get_degroot_trust_matrix(g, self_weight=0.5) for k, g in G.items()}
Q = {k: q_sequence(w) for k, w in W.items()}
PI2 = {k: float(np.sum((np.array([g.degree(v) for v in sorted(g.nodes())], float)
                        / sum(d for _, d in g.degree())) ** 2)) for k, g in G.items()}

failures = 0


def check(label, paper, actual, tol):
    global failures
    ok = abs(paper - actual) <= tol
    failures += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {label:58s} paper={paper:<10g} computed={actual:.6g}")


def check_le(label, bound, actual):
    global failures
    ok = actual <= bound
    failures += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {label:58s} paper bound<={bound:<8g} computed={actual:.6g}")


q = Q["ws"]
A30, B30 = SIG_H2 * q[T], SIG_H2 * (1 - q[T])
check("A_30 (WS)", 0.2285, A30, 5e-5)
check("B_30 (WS)", 224.7715, B30, 5e-4)


def rho_star(alpha, kind):                       # Eq. (15)
    g = 1 - (1 - alpha) ** (2 * T)
    human = (1 - alpha) ** (2 * T) * mse_human(0.0, q[T])
    e_ai = (e_dyn(alpha, 0.0, q) if kind == "dyn" else e_stat(alpha, 0.0, W["ws"])) - human
    return (e_ai - A30 * g) / (B30 * g)


check("crossover rho_h*(alpha=1)  [%]", 8.085, 100 * rho_star(1.0, "dyn"), 5e-4)
check("crossover rho_h*(0.10), dynamic  [%]", 1.87, 100 * rho_star(0.10, "dyn"), 5e-3)
check("crossover rho_h*(0.40), dynamic  [%]", 3.28, 100 * rho_star(0.40, "dyn"), 5e-3)
check("crossover rho_h*(0.10), static  [%]", 7.42, 100 * rho_star(0.10, "stat"), 5e-3)
check("rule of thumb (mu^2+rho*sig^2)/sig_h^2  [%]", 8.18, 100 * (MU**2 + RHO_AI * SIG_AI2) / SIG_H2, 5e-3)

r = minimize_scalar(lambda a: e_dyn(a, 0.0, q), bounds=(1e-6, 0.1), method="bounded", options={"xatol": 1e-10})
check("rho_h=0 dynamic optimum alpha*", 0.0017, r.x, 5e-5)
# paper quotes ~5.0%, computed from the already-rounded alpha*=0.0017; the unrounded value is ~4.9%
check("rho_h=0 dynamic optimum w_cum*  [%] (paper rounds alpha first)", 5.0, 100 * (1 - (1 - r.x) ** T), 0.2)
check("rho_h=0 dynamic optimum MSE", 0.217, r.fun, 5e-4)

# O(1/N) residual neglected in Proposition 2 (at the Prop-2 optimum, over the rho_h grid)
worst = {k: 0.0 for k in W}
for k, Wk in W.items():
    for rh in (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
        M = mse_human(rh, Q[k][T]); wopt = M / (M + MU**2 + RHO_AI * SIG_AI2)
        a = 1 - (1 - wopt) ** (1 / T)
        n = Wk.shape[0]; qv, v = np.ones(n) / n, np.zeros(n)
        for j in range(T):
            v += a * (1 - a) ** j * qv; qv = qv @ Wk
        worst[k] = max(worst[k], (1 - RHO_AI) * SIG_AI2 * float(v @ v))
check_le("O(1/N) residual, WS (paper: <=0.002)", 0.002, worst["ws"])
check_le("O(1/N) residual, ER (paper: <=0.002)", 0.002, worst["er"])
check_le("O(1/N) residual, BA (paper: <=0.004)", 0.004, worst["ba"])

# stationary-surrogate discrepancy bound (Sec. III-C-a)
def bound(k, a, rh=0.0):
    d = [abs(x - PI2[k]) for x in Q[k]]
    return (SIG_H2 * (1 - rh) * (1 - a) ** (2 * T) * d[T]
            + a**2 * (1 - RHO_AI) * SIG_AI2 * sum((1 - a) ** (2 * k2) * d[k2] for k2 in range(T)))
grid = np.linspace(0.01, 1.0, 100)
check_le("surrogate bound, WS, alpha>=0.01 (paper: <0.00031)", 0.00031, max(bound("ws", a) for a in grid))
check_le("surrogate bound, ER, alpha>=0.01 (paper: <0.00031)", 0.00031, max(bound("er", a) for a in grid))
check_le("surrogate bound, BA (paper: <0.0024)", 0.0024, max(bound("ba", a) for a in grid))

# horizon invariance of the exact finite-N static optimum (rho_h=0.05)
wstar = {}
for TT in (10, 30, 60):
    Tsave = T
    globals()["T"] = TT
    res = minimize_scalar(lambda w: e_stat(1 - (1 - w) ** (1 / TT), 0.05, W["ws"]),
                          bounds=(1e-4, 0.9999), method="bounded", options={"xatol": 1e-10})
    wstar[TT] = res.x
    globals()["T"] = Tsave
spread = 100 * (max(wstar.values()) - min(wstar.values())) / wstar[30]
check("w*_cum at rho_h=0.05, T=30  [%]", 38.4, 100 * wstar[30], 0.05)
check_le("relative spread of w*_cum across T in {10,30,60} [%] (paper <0.02)", 0.02, spread)

# isolated single-user optima
w_iso = 225 / 245
mse_iso = 225 * (1 - w_iso) ** 2 + 20 * w_iso**2
check("isolated static w*  [%]", 91.8, 100 * w_iso, 0.05)
check("isolated static MSE", 18.37, mse_iso, 5e-3)
check("isolated static cut (x)", 12.25, 225 / mse_iso, 5e-3)
iso_dyn = minimize_scalar(
    lambda a: (1 - a) ** (2 * T) * 225 + 4 * (1 - (1 - a) ** T) ** 2
    + a * (1 - (1 - a) ** (2 * T)) / (2 - a) * SIG_AI2,
    bounds=(1e-4, 0.5), method="bounded", options={"xatol": 1e-10})
check("isolated dynamic alpha", 0.106, iso_dyn.x, 5e-4)
check("isolated dynamic MSE", 4.89, iso_dyn.fun, 5e-3)
check("isolated dynamic cut (x)", 46.0, 225 / iso_dyn.fun, 0.05)

# HHI oligopoly formula (equal shares, rho_within=0.90, rho_between=0.50).
# Sec. V-C quotes the large-N limit (no 1/N term); Sec. V-G quotes the finite-N (N=1000) formula.
for M, paper in ((1, 18.40), (2, 15.20), (3, 14.13), (5, 13.28)):
    rho_eff = 0.5 + 0.4 / M
    check(f"HHI MSE, large-N limit, M={M} (Sec. V-C)", paper, MU**2 + SIG_AI2 * rho_eff, 6e-3)
for M, paper in ((2, 15.205), (3, 14.139), (5, 13.287)):
    rho_eff = 0.5 + 0.4 / M
    check(f"HHI MSE, finite N=1000, M={M} (Sec. V-G)", paper, MU**2 + SIG_AI2 * (1 / N + (N - 1) / N * rho_eff), 6e-4)
check("HHI finite-N, 60/25/15 triopoly (Sec. V-G)", 14.853, MU**2 + SIG_AI2 * (1 / N + (N - 1) / N * (0.5 + 0.4 * 0.445)), 6e-4)
check("HHI asymptote (M -> infinity)", 12.00, MU**2 + SIG_AI2 * 0.5, 1e-9)
check("HHI asymptote at N=1000 (paper: 12.01)", 12.01, MU**2 + SIG_AI2 * (1 / N + (N - 1) / N * 0.5), 6e-3)

# run-count arithmetic
check("total simulated runs", 297700, 99000 + 140000 + 40000 + 1500 + 4000 + 2700 + 4000 + 6500, 0)

print("\nALL ANALYTICAL CLAIMS REPRODUCED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
